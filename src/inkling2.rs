//! Inkling 2 Mini (`inkling2_loop`) text forward, one token at a time.
//!
//! The graph matches llama.cpp `src/models/inkling2.cpp` and
//! `inkling2-loop.cpp` at build b12617: depth-residual mix, L2-clipped
//! relative-position attention, short convolution, SiTU experts, and the
//! cross-pass message controllers. Weights stay memory-mapped. IQ4_NL and
//! Q8_0 products go through the existing matvec kernels.
//!
//! Vision and the inkling2 pre-tokenizer are not implemented. Pass token ids
//! produced by llama.cpp so a logit comparison does not depend on a regex.
//! Call [`crate::pool::init`] before the first forward; the first caller of
//! the global pool wins.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

use crate::backend::{Backend, Matrix};
use crate::cpu::CpuBackend;
use crate::gguf::{GgufFile, GgufInfo, Value};
use crate::quant::{dequantize_row, f16_to_f32, f32_to_f16, GgmlType};

const N_EMBD: usize = 2304;
const N_FF: usize = 1152;
const N_HEAD: usize = 24;
const N_KV: usize = 8;
const HEAD_DIM: usize = 128;
const N_REL: usize = 16;
const N_EXPERT: usize = 128;
const N_USED: usize = 8;
const N_PHYS: usize = 24;
const N_CONV: usize = 4;
const HIST: usize = N_CONV - 1;
const CORE_START: usize = 6;
const CORE_END: usize = 18;
const N_PASSES: usize = 3;
const CORE_LEN: usize = CORE_END - CORE_START;
const N_SLOT: usize = N_PHYS + (N_PASSES - 1) * CORE_LEN;
const RANK: usize = 64;
const N_CTRL: usize = 4;
const BLOCK: usize = 6;
const QK_CLIP: f32 = 22.627_417;
const REL_CLIP: f32 = 8.0;
const REL_EXTENT: usize = 1024;
const SWA: usize = 1024;
const LOG_FLOOR: f32 = 8192.0;
const LOG_ALPHA: f32 = 0.1;
const SITU_BETA: f32 = 4.0;
const SITU_LINEAR: f32 = 25.0;
const EXPERT_SCALE: f32 = 8.0;
const SOFTCAP: f32 = 30.0;
const EPS: f32 = 1e-6;
const ROUTER_EPS: f64 = 1e-20;
/// K || V || attention output || FFN output. Matches `n_sconv_channels`.
const CONV_CH: usize = 2 * (HEAD_DIM * N_KV) + 2 * N_EMBD;
const KV_CH: usize = HEAD_DIM * N_KV;
const ATTN_Q: usize = HEAD_DIM * N_HEAD;
const GROUP: usize = N_HEAD / N_KV;
const MAX_CONTEXT: usize = 1_048_576;
const Q2_START_CONTEXT: usize = 131_073;
const Q2_BYTES: usize = HEAD_DIM / 4;
const LM2: [f32; 4] = [-1.510_4, -0.452_8, 0.452_8, 1.510_4];

pub struct InklingModel {
    file: GgufFile,
    vocab_rows: usize,
    eos: u32,
    /// `true` where the GGUF pattern marks a sliding-window layer.
    swa: [bool; N_PHYS],
}

struct Scratch {
    hidden: Vec<f32>,
    saved: Vec<f32>,
    a: Vec<f32>,
    b: Vec<f32>,
    c: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    r: Vec<f32>,
    gate: Vec<f32>,
    attn: Vec<f32>,
    cat: Vec<f32>,
    rank: Vec<f32>,
    gain: Vec<f32>,
    forget: Vec<f32>,
    router: Vec<f32>,
    select: Vec<f32>,
    gate_up: Vec<f32>,
    ff: Vec<f32>,
    expert: Vec<f32>,
    moe: Vec<f32>,
    taps: Vec<f32>,
}

pub struct InklingSession {
    model: InklingModel,
    context: usize,
    /// `[slot][pos][kv head][dim]`, filled in position order.
    k_cache: Vec<f32>,
    v_cache: Vec<f32>,
    /// Long contexts use symmetric per-head Q8 storage. Sliding-window slots
    /// are ring buffers; global slots retain the complete context.
    k_cache_q8: Option<Q8KvCache>,
    v_cache_q8: Option<Q8KvCache>,
    /// Million-token contexts keep a Q8 recent ring and compress the eight
    /// global visits' full history to two bits per rotated coordinate.
    k_cache_q2: Option<Q2KvCache>,
    v_cache_q2: Option<Q2KvCache>,
    /// `[slot][time][channel]`. Time 0 is the oldest sample.
    conv: Vec<f32>,
    pos: usize,
    scratch: Scratch,
    logits: Vec<f32>,
}

struct Q2KvCache {
    data: Vec<u8>,
    /// Keys need one RMS scale per vector. Values are unit-RMS by construction.
    scales: Option<Vec<u16>>,
    slot_offsets: [usize; N_SLOT],
    slot_caps: [usize; N_SLOT],
    recent: Q8KvCache,
}

impl Q2KvCache {
    fn new(context: usize, pattern: &[bool; N_PHYS], scaled: bool) -> Self {
        let mut slot_offsets = [0usize; N_SLOT];
        let mut slot_caps = [0usize; N_SLOT];
        let mut vectors = 0usize;
        for slot in 0..N_SLOT {
            let phys = if slot < N_PHYS {
                slot
            } else {
                CORE_START + (slot - N_PHYS) % CORE_LEN
            };
            slot_offsets[slot] = vectors;
            if !pattern[phys] {
                slot_caps[slot] = context;
                vectors += N_KV * context;
            }
        }
        let recent_pattern = [true; N_PHYS];
        Self {
            data: vec![0; vectors * Q2_BYTES],
            scales: scaled.then(|| vec![f32_to_f16(1.0); vectors]),
            slot_offsets,
            slot_caps,
            recent: Q8KvCache::new(context.min(SWA), &recent_pattern),
        }
    }

    fn vector(&self, slot: usize, head: usize, pos: usize) -> usize {
        self.slot_offsets[slot] + head * self.slot_caps[slot] + pos
    }

    fn store(&mut self, slot: usize, pos: usize, values: &[f32], swa: bool) {
        self.recent.store(slot, pos, values);
        if swa {
            return;
        }
        let mut rotated = [0.0f32; HEAD_DIM];
        for head in 0..N_KV {
            rotated.copy_from_slice(&values[head * HEAD_DIM..(head + 1) * HEAD_DIM]);
            srht_forward(&mut rotated);
            let scale = if self.scales.is_some() {
                let square_sum: f32 = rotated.iter().map(|x| x * x).sum();
                (square_sum / HEAD_DIM as f32).sqrt().max(f32::MIN_POSITIVE)
            } else {
                1.0
            };
            let vector = self.vector(slot, head, pos);
            if let Some(scales) = &mut self.scales {
                scales[vector] = f32_to_f16(scale);
            }
            let at = vector * Q2_BYTES;
            pack_lm2(&rotated, scale, &mut self.data[at..at + Q2_BYTES]);
        }
    }

    fn bytes(&self) -> usize {
        self.data.len() + self.scales.as_ref().map_or(0, |x| x.len() * 2) + self.recent.bytes()
    }
}

struct Q8KvCache {
    data: Vec<i8>,
    scales: Vec<f32>,
    slot_offsets: [usize; N_SLOT],
    slot_caps: [usize; N_SLOT],
}

impl Q8KvCache {
    fn new(context: usize, pattern: &[bool; N_PHYS]) -> Self {
        let mut slot_offsets = [0usize; N_SLOT];
        let mut slot_caps = [0usize; N_SLOT];
        let mut vectors = 0usize;
        for slot in 0..N_SLOT {
            let phys = if slot < N_PHYS {
                slot
            } else {
                CORE_START + (slot - N_PHYS) % CORE_LEN
            };
            let cap = if pattern[phys] {
                context.min(SWA)
            } else {
                context
            };
            slot_offsets[slot] = vectors;
            slot_caps[slot] = cap;
            vectors += N_KV * cap;
        }
        Self {
            data: vec![0; vectors * HEAD_DIM],
            scales: vec![1.0; vectors],
            slot_offsets,
            slot_caps,
        }
    }

    fn vector(&self, slot: usize, head: usize, pos: usize) -> usize {
        self.slot_offsets[slot] + head * self.slot_caps[slot] + pos % self.slot_caps[slot]
    }

    fn store(&mut self, slot: usize, pos: usize, values: &[f32]) {
        for head in 0..N_KV {
            let src = &values[head * HEAD_DIM..(head + 1) * HEAD_DIM];
            let vector = self.vector(slot, head, pos);
            let at = vector * HEAD_DIM;
            let max = src.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
            let scale = if max > 0.0 { max / 127.0 } else { 1.0 };
            self.scales[vector] = scale;
            for (dst, &value) in self.data[at..at + HEAD_DIM].iter_mut().zip(src) {
                *dst = (value / scale).round().clamp(-127.0, 127.0) as i8;
            }
        }
    }

    fn bytes(&self) -> usize {
        self.data.len() + self.scales.len() * std::mem::size_of::<f32>()
    }
}

pub struct GenerateReport {
    pub prompt_tokens: usize,
    pub prompt_secs: f64,
    pub generated: Vec<u32>,
    /// Forwards of already-sampled tokens. One per generated token.
    pub gen_secs: f64,
    pub prompt_top: Vec<(u32, f32)>,
}

impl InklingModel {
    pub fn open(path: &str) -> Result<Self, String> {
        let file = GgufFile::open(path).map_err(|e| e.to_string())?;
        let info = &file.info;
        if info.architecture() != Some("inkling2_loop") {
            return Err(format!(
                "expected architecture inkling2_loop, found {}",
                info.architecture().unwrap_or("nothing")
            ));
        }
        expect_u64(info, "inkling2_loop.block_count", N_PHYS as u64)?;
        expect_u64(info, "inkling2_loop.embedding_length", N_EMBD as u64)?;
        expect_u64(info, "inkling2_loop.expert_count", N_EXPERT as u64)?;
        expect_u64(info, "inkling2_loop.expert_used_count", N_USED as u64)?;
        expect_u64(info, "inkling2_loop.loop.start", CORE_START as u64)?;
        expect_u64(info, "inkling2_loop.loop.end", CORE_END as u64)?;
        expect_u64(info, "inkling2_loop.loop.count", N_PASSES as u64)?;
        expect_u64(info, "inkling2_loop.loop.gate_rank", RANK as u64)?;
        expect_u64(info, "inkling2_loop.attn_res.block_size", BLOCK as u64)?;
        expect_u64(info, "inkling2_loop.shortconv.l_cache", N_CONV as u64)?;
        expect_u64(info, "inkling2_loop.vocab_size_unpadded", 200_058)?;
        let pattern = info
            .get("inkling2_loop.attention.sliding_window_pattern")
            .and_then(Value::as_array)
            .ok_or("missing sliding_window_pattern")?;
        if pattern.len() != N_PHYS {
            return Err(format!(
                "sliding_window_pattern has {} entries, expected {N_PHYS}",
                pattern.len()
            ));
        }
        let mut swa = [false; N_PHYS];
        for (i, value) in pattern.iter().enumerate() {
            swa[i] = value
                .as_bool()
                .ok_or("sliding_window_pattern entry is not a bool")?;
        }
        let model = Self {
            vocab_rows: 200_058,
            eos: info
                .get("tokenizer.ggml.eos_token_id")
                .and_then(Value::as_u64)
                .unwrap_or(200_006) as u32,
            swa,
            file,
        };
        model.require(
            "blk.0.ffn_gate_up_exps.weight",
            &[N_EMBD, 2 * N_FF, N_EXPERT],
        )?;
        model.require("blk.0.ffn_down_exps.weight", &[N_FF, N_EMBD, N_EXPERT])?;
        model.require("blk.0.attn_norm.weight", &[N_EMBD])?;
        model.require("blk.5.attn_q_inp_norm.weight", &[N_EMBD])?;
        model.require("blk.6.loop_q_ctrl_down.weight", &[2 * N_EMBD, RANK])?;
        model.require("blk.6.loop_msg_query.weight", &[N_EMBD, N_CTRL])?;
        model.require("output.weight", &[N_EMBD, 201_024])?;
        Ok(model)
    }

    pub fn eos(&self) -> u32 {
        self.eos
    }

    fn require(&self, name: &str, dims: &[usize]) -> Result<(), String> {
        let info = self
            .file
            .info
            .tensor(name)
            .ok_or_else(|| format!("missing tensor {name}"))?;
        let got: Vec<usize> = info.dimensions.iter().map(|&d| d as usize).collect();
        if got != dims {
            return Err(format!(
                "tensor {name} has shape {got:?}, expected {dims:?}"
            ));
        }
        Ok(())
    }

    fn tensor<'a>(&'a self, name: &str) -> Result<(&'a [u8], GgmlType, Vec<usize>), String> {
        let info = self
            .file
            .info
            .tensor(name)
            .ok_or_else(|| format!("missing tensor {name}"))?;
        let kind = info
            .kind()
            .filter(|kind| kind.is_supported())
            .ok_or_else(|| format!("{name} has an unsupported type"))?;
        let bytes = self.file.tensor_bytes(info).map_err(|e| e.to_string())?;
        Ok((
            bytes,
            kind,
            info.dimensions.iter().map(|&d| d as usize).collect(),
        ))
    }

    fn matrix<'a>(&'a self, name: &str) -> Result<Matrix<'a>, String> {
        let (bytes, kind, dims) = self.tensor(name)?;
        if dims.len() != 2 {
            return Err(format!("{name} is rank {}, expected a matrix", dims.len()));
        }
        Matrix::new(kind, dims[1], dims[0], bytes).map_err(|e| format!("{name}: {e}"))
    }

    fn f32<'a>(&'a self, name: &str) -> Result<&'a [f32], String> {
        let (bytes, kind, _) = self.tensor(name)?;
        if kind != GgmlType::F32 {
            return Err(format!("{name} is {}, expected F32", kind.name()));
        }
        if !(bytes.as_ptr() as usize).is_multiple_of(4) || !bytes.len().is_multiple_of(4) {
            return Err(format!(
                "{name} is not a whole number of aligned f32 values"
            ));
        }
        // SAFETY: GGUF aligns tensor payloads to 32 bytes. The map is
        // read-only, little-endian, and the byte length is a multiple of 4.
        Ok(unsafe { std::slice::from_raw_parts(bytes.as_ptr().cast::<f32>(), bytes.len() / 4) })
    }

    fn expert<'a>(&'a self, name: &str, index: usize) -> Result<Matrix<'a>, String> {
        let (bytes, kind, dims) = self.tensor(name)?;
        if dims.len() != 3 || index >= dims[2] {
            return Err(format!("{name} has no expert {index}"));
        }
        let row_bytes = kind
            .row_bytes(dims[0])
            .ok_or_else(|| format!("{name} row is not a whole number of blocks"))?;
        let one = row_bytes * dims[1];
        let start = one * index;
        Matrix::new(kind, dims[1], dims[0], &bytes[start..start + one])
            .map_err(|e| format!("{name} expert {index}: {e}"))
    }

    fn embed(&self, token: u32, out: &mut [f32]) -> Result<(), String> {
        let (bytes, kind, dims) = self.tensor("token_embd.weight")?;
        if dims.len() != 2 || dims[0] != N_EMBD || token as usize >= dims[1] {
            return Err(format!("token {token} is outside the embedding table"));
        }
        let row_bytes = kind
            .row_bytes(N_EMBD)
            .ok_or("embedding row is not a whole number of blocks")?;
        let start = token as usize * row_bytes;
        dequantize_row(kind, &bytes[start..start + row_bytes], out);
        Ok(())
    }
}

impl InklingSession {
    pub fn new(model: InklingModel, context: usize) -> Result<Self, String> {
        if !(1..=MAX_CONTEXT).contains(&context) {
            return Err(format!(
                "inkling context for this runner must be 1..={MAX_CONTEXT}"
            ));
        }
        let vocab = model.vocab_rows;
        let q2 = context >= Q2_START_CONTEXT || std::env::var_os("KLLM_INKLING_LM2_KV").is_some();
        let q8 = !q2 && (context > 8192 || std::env::var_os("KLLM_INKLING_Q8_KV").is_some());
        let kv = if q8 || q2 {
            0
        } else {
            N_SLOT * context * N_KV * HEAD_DIM
        };
        let k_cache_q8 = q8.then(|| Q8KvCache::new(context, &model.swa));
        let v_cache_q8 = q8.then(|| Q8KvCache::new(context, &model.swa));
        let k_cache_q2 = q2.then(|| Q2KvCache::new(context, &model.swa, true));
        let v_cache_q2 = q2.then(|| Q2KvCache::new(context, &model.swa, false));
        if let (Some(k), Some(v)) = (&k_cache_q8, &v_cache_q8) {
            eprintln!(
                "kllm inkling: Q8 KV with bounded sliding windows, {:.2} GiB for context {context}",
                (k.bytes() + v.bytes()) as f64 / (1024.0 * 1024.0 * 1024.0)
            );
        }
        if let (Some(k), Some(v)) = (&k_cache_q2, &v_cache_q2) {
            eprintln!(
                "kllm inkling: SRHT LM2 far KV plus Q8 recent windows, {:.2} GiB for context {context}",
                (k.bytes() + v.bytes()) as f64 / (1024.0 * 1024.0 * 1024.0)
            );
        }
        Ok(Self {
            model,
            context,
            k_cache: vec![0.0; kv],
            v_cache: vec![0.0; kv],
            k_cache_q8,
            v_cache_q8,
            k_cache_q2,
            v_cache_q2,
            conv: vec![0.0; N_SLOT * HIST * CONV_CH],
            pos: 0,
            scratch: Scratch::new(),
            logits: vec![0.0; vocab],
        })
    }

    pub fn logits(&self) -> &[f32] {
        &self.logits
    }

    pub fn eos(&self) -> u32 {
        self.model.eos
    }

    pub fn forward(&mut self, token: u32) -> Result<(), String> {
        if self.pos >= self.context {
            return Err(format!("context {} is full", self.context));
        }
        self.model.embed(token, &mut self.scratch.hidden)?;
        {
            let weight = self.model.f32("token_embd_norm.weight")?;
            rms_weight_inplace(&mut self.scratch.hidden, weight, EPS);
        }

        let mut blocks: Vec<Vec<f32>> = Vec::with_capacity(8);
        for ip in 0..CORE_START {
            self.layer(ip, ip, &mut blocks, None)?;
        }
        let prelude = self.scratch.hidden.clone();
        let prelude_blocks = blocks.clone();
        let mut bank: Vec<Vec<f32>> = Vec::new();
        let mut bank_out: Vec<f32> = Vec::new();
        for pass in 0..N_PASSES {
            if pass > 0 {
                self.scratch.hidden.copy_from_slice(&prelude);
                blocks.clone_from(&prelude_blocks);
            }
            for ip in CORE_START..CORE_END {
                let slot = if pass == 0 {
                    ip
                } else {
                    N_PHYS + (pass - 1) * CORE_LEN + (ip - CORE_START)
                };
                let messages = if pass == 0 {
                    None
                } else {
                    let query = self.model.f32(&format!("blk.{ip}.loop_msg_query.weight"))?;
                    Some(mix(&bank, &bank_out, query, N_CTRL))
                };
                self.layer(slot, ip, &mut blocks, messages.as_deref())?;
            }
            let skip = prelude_blocks.len() + 1;
            bank = blocks.get(skip..).unwrap_or(&[]).to_vec();
            bank_out.clone_from(&self.scratch.hidden);
        }
        for ip in CORE_END..N_PHYS {
            self.layer(ip, ip, &mut blocks, None)?;
        }
        self.output_head(&blocks)?;
        self.pos += 1;
        Ok(())
    }

    fn layer(
        &mut self,
        slot: usize,
        phys: usize,
        blocks: &mut Vec<Vec<f32>>,
        messages: Option<&[f32]>,
    ) -> Result<(), String> {
        let swa = self.model.swa[phys];
        self.scratch.saved.copy_from_slice(&self.scratch.hidden);
        if phys == 0 {
            let h = self.scratch.hidden.clone();
            self.scratch.a.clone_from(&h);
            self.scratch.b.clone_from(&h);
            self.scratch.c.clone_from(&h);
        } else {
            let name = format!("blk.{phys}.attn_res_query.weight");
            let query = self.model.f32(&name)?;
            let nq = query.len() / N_EMBD;
            let expect = if swa { 1 } else { 3 };
            if nq != expect {
                return Err(format!(
                    "{name} has {nq} queries, a {} layer has {expect}",
                    if swa { "sliding-window" } else { "full" }
                ));
            }
            let mixed = mix(blocks, &self.scratch.hidden, query, nq);
            copy_queries(&mixed, nq, &mut self.scratch);
        }
        if let Some(messages) = messages {
            let cur_q = self.scratch.a.clone();
            let cur_k = self.scratch.b.clone();
            let cur_v = self.scratch.c.clone();
            let msg_q = messages[..N_EMBD].to_vec();
            let msg_k = messages[N_EMBD..2 * N_EMBD].to_vec();
            let msg_v = messages[2 * N_EMBD..3 * N_EMBD].to_vec();
            apply_control(&self.model, phys, "q", &cur_q, &msg_q, &mut self.scratch)?;
            apply_control(&self.model, phys, "k", &cur_k, &msg_k, &mut self.scratch)?;
            apply_control(&self.model, phys, "v", &cur_v, &msg_v, &mut self.scratch)?;
        }
        if swa && messages.is_some() {
            let w = self.model.f32(&format!("blk.{phys}.attn_norm.weight"))?;
            rms_weight_inplace(&mut self.scratch.a, w, EPS);
            rms_weight_inplace(&mut self.scratch.b, w, EPS);
            rms_weight_inplace(&mut self.scratch.c, w, EPS);
        } else if swa {
            let w = self.model.f32(&format!("blk.{phys}.attn_norm.weight"))?;
            rms_weight_inplace(&mut self.scratch.a, w, EPS);
            self.scratch.b.copy_from_slice(&self.scratch.a);
            self.scratch.c.copy_from_slice(&self.scratch.a);
        } else {
            let wq = self
                .model
                .f32(&format!("blk.{phys}.attn_q_inp_norm.weight"))?;
            let wk = self
                .model
                .f32(&format!("blk.{phys}.attn_k_inp_norm.weight"))?;
            let wv = self
                .model
                .f32(&format!("blk.{phys}.attn_v_inp_norm.weight"))?;
            rms_weight_inplace(&mut self.scratch.a, wq, EPS);
            rms_weight_inplace(&mut self.scratch.b, wk, EPS);
            rms_weight_inplace(&mut self.scratch.c, wv, EPS);
        }

        matvec(
            &self.model,
            &format!("blk.{phys}.attn_q.weight"),
            &self.scratch.a,
            &mut self.scratch.q,
        )?;
        matvec(
            &self.model,
            &format!("blk.{phys}.attn_k.weight"),
            &self.scratch.b,
            &mut self.scratch.k,
        )?;
        matvec(
            &self.model,
            &format!("blk.{phys}.attn_v.weight"),
            &self.scratch.c,
            &mut self.scratch.v,
        )?;
        matvec(
            &self.model,
            &format!("blk.{phys}.attn_rel.weight"),
            &self.scratch.a,
            &mut self.scratch.r,
        )?;

        if swa {
            let cur_k = self.scratch.k.clone();
            let wk = self.model.f32(&format!("blk.{phys}.attn_k_conv.weight"))?;
            convolve(
                &mut self.conv,
                slot,
                0,
                KV_CH,
                &cur_k,
                wk,
                None,
                &mut self.scratch.expert,
            );
            self.scratch
                .k
                .copy_from_slice(&self.scratch.expert[..KV_CH]);
            let cur_v = self.scratch.v.clone();
            let wv = self.model.f32(&format!("blk.{phys}.attn_v_conv.weight"))?;
            convolve(
                &mut self.conv,
                slot,
                KV_CH,
                KV_CH,
                &cur_v,
                wv,
                None,
                &mut self.scratch.expert,
            );
            self.scratch
                .v
                .copy_from_slice(&self.scratch.expert[..KV_CH]);
        } else {
            matvec(
                &self.model,
                &format!("blk.{phys}.attn_k_conv_proj.weight"),
                &self.scratch.b,
                &mut self.scratch.taps,
            )?;
            let cur_k = self.scratch.k.clone();
            let dyn_k = self.scratch.taps.clone();
            let wk = self.model.f32(&format!("blk.{phys}.attn_k_conv.weight"))?;
            convolve(
                &mut self.conv,
                slot,
                0,
                KV_CH,
                &cur_k,
                wk,
                Some(&dyn_k),
                &mut self.scratch.expert,
            );
            self.scratch
                .k
                .copy_from_slice(&self.scratch.expert[..KV_CH]);
            matvec(
                &self.model,
                &format!("blk.{phys}.attn_v_conv_proj.weight"),
                &self.scratch.c,
                &mut self.scratch.taps,
            )?;
            let cur_v = self.scratch.v.clone();
            let dyn_v = self.scratch.taps.clone();
            let wv = self.model.f32(&format!("blk.{phys}.attn_v_conv.weight"))?;
            convolve(
                &mut self.conv,
                slot,
                KV_CH,
                KV_CH,
                &cur_v,
                wv,
                Some(&dyn_v),
                &mut self.scratch.expert,
            );
            self.scratch
                .v
                .copy_from_slice(&self.scratch.expert[..KV_CH]);
        }

        let q_clip = self.model.f32(&format!("blk.{phys}.attn_q_clip.weight"))?;
        clip_heads(&mut self.scratch.q, N_HEAD, HEAD_DIM, Some(q_clip), QK_CLIP);
        clip_heads(&mut self.scratch.k, N_KV, HEAD_DIM, None, QK_CLIP);
        rms_heads(&mut self.scratch.v, N_KV, HEAD_DIM, EPS);
        let r_clip = self
            .model
            .f32(&format!("blk.{phys}.attn_rel_clip.weight"))?;
        clip_heads(&mut self.scratch.r, N_HEAD, N_REL, Some(r_clip), REL_CLIP);
        if !swa {
            let scale = tau(self.pos);
            for value in &mut self.scratch.q {
                *value *= scale;
            }
            for value in &mut self.scratch.r {
                *value *= scale;
            }
        }

        matvec(
            &self.model,
            &format!("blk.{phys}.attn_sink_proj.weight"),
            &self.scratch.a,
            &mut self.scratch.taps[..N_HEAD],
        )?;
        let sinks = self.scratch.taps[..N_HEAD].to_vec();
        let bias = self
            .model
            .f32(&format!("blk.{phys}.attn_rel_bias.weight"))?;
        if let (Some(k_cache), Some(v_cache)) = (&mut self.k_cache_q2, &mut self.v_cache_q2) {
            attend_q2(
                &self.scratch.q,
                &self.scratch.k,
                &self.scratch.v,
                &self.scratch.r,
                &sinks,
                bias,
                k_cache,
                v_cache,
                slot,
                self.pos,
                swa,
                &mut self.scratch.gate,
            );
        } else if let (Some(k_cache), Some(v_cache)) = (&mut self.k_cache_q8, &mut self.v_cache_q8)
        {
            attend_q8(
                &self.scratch.q,
                &self.scratch.k,
                &self.scratch.v,
                &self.scratch.r,
                &sinks,
                bias,
                k_cache,
                v_cache,
                slot,
                self.pos,
                swa,
                &mut self.scratch.gate,
            );
        } else {
            attend(
                &self.scratch.q,
                &self.scratch.k,
                &self.scratch.v,
                &self.scratch.r,
                &sinks,
                bias,
                &mut self.k_cache,
                &mut self.v_cache,
                slot,
                self.pos,
                self.context,
                swa,
                &mut self.scratch.gate,
            );
        }

        matvec(
            &self.model,
            &format!("blk.{phys}.attn_gate.weight"),
            &self.scratch.a,
            &mut self.scratch.q,
        )?;
        for i in 0..ATTN_Q {
            self.scratch.gate[i] *= sigmoid(self.scratch.q[i]);
        }
        matvec(
            &self.model,
            &format!("blk.{phys}.attn_output.weight"),
            &self.scratch.gate,
            &mut self.scratch.attn,
        )?;
        let cur_attn = self.scratch.attn.clone();
        let post = self
            .model
            .f32(&format!("blk.{phys}.attn_post_conv.weight"))?;
        convolve(
            &mut self.conv,
            slot,
            2 * KV_CH,
            N_EMBD,
            &cur_attn,
            post,
            None,
            &mut self.scratch.moe,
        );
        self.scratch.attn.copy_from_slice(&self.scratch.moe);

        if phys.is_multiple_of(BLOCK) {
            blocks.push(self.scratch.saved.clone());
            self.scratch.hidden.copy_from_slice(&self.scratch.attn);
        } else {
            for i in 0..N_EMBD {
                self.scratch.hidden[i] = self.scratch.saved[i] + self.scratch.attn[i];
            }
        }

        self.scratch.saved.copy_from_slice(&self.scratch.hidden);
        let ffn_q = self
            .model
            .f32(&format!("blk.{phys}.ffn_res_query.weight"))?;
        let mixed = mix(blocks, &self.scratch.hidden, ffn_q, 1);
        self.scratch.a.copy_from_slice(&mixed);
        if let Some(messages) = messages {
            let cur = self.scratch.a.clone();
            let msg = messages[3 * N_EMBD..4 * N_EMBD].to_vec();
            apply_control(&self.model, phys, "ffn", &cur, &msg, &mut self.scratch)?;
        }
        {
            let w = self.model.f32(&format!("blk.{phys}.ffn_norm.weight"))?;
            rms_weight_inplace(&mut self.scratch.a, w, EPS);
        }
        self.moe(phys)?;
        let cur_moe = self.scratch.moe.clone();
        let post = self
            .model
            .f32(&format!("blk.{phys}.ffn_post_conv.weight"))?;
        convolve(
            &mut self.conv,
            slot,
            2 * KV_CH + N_EMBD,
            N_EMBD,
            &cur_moe,
            post,
            None,
            &mut self.scratch.expert,
        );
        for i in 0..N_EMBD {
            self.scratch.hidden[i] = self.scratch.saved[i] + self.scratch.expert[i];
        }
        if std::env::var_os("KLLM_INKLING_TRACE").is_some() {
            let mut sum = 0.0f64;
            for value in &self.scratch.hidden {
                sum += f64::from(*value) * f64::from(*value);
            }
            eprintln!(
                "inkling trace pos {} slot {slot} phys {phys} l2 {:.6}",
                self.pos,
                sum.sqrt()
            );
        }
        Ok(())
    }

    fn moe(&mut self, phys: usize) -> Result<(), String> {
        matvec(
            &self.model,
            &format!("blk.{phys}.ffn_gate_inp.weight"),
            &self.scratch.a,
            &mut self.scratch.router,
        )?;
        let bias = self
            .model
            .f32(&format!("blk.{phys}.exp_probs_b.bias"))
            .unwrap_or(&[]);
        for i in 0..N_EXPERT {
            let p = sigmoid(self.scratch.router[i]);
            self.scratch.router[i] = p;
            self.scratch.select[i] = p + bias.get(i).copied().unwrap_or(0.0);
        }
        let picks = topk(&self.scratch.select, N_USED);
        let mut sum = 0.0f64;
        for &index in &picks {
            sum += f64::from(self.scratch.router[index]);
        }
        let inv = (1.0 / (sum + ROUTER_EPS)) as f32;
        self.scratch.moe.fill(0.0);
        let input = self.scratch.a.clone();
        for &index in &picks {
            let weight = self.scratch.router[index] * inv * EXPERT_SCALE;
            let up = self
                .model
                .expert(&format!("blk.{phys}.ffn_gate_up_exps.weight"), index)?;
            timed_matvec(up, &input, &mut self.scratch.gate_up).map_err(|e| e.to_string())?;
            // The GGUF stores gate in the first half and up in the second.
            // Set this only to test the opposite split against llama.cpp.
            if std::env::var_os("KLLM_INKLING_SWAP_GATE").is_some() {
                for i in 0..N_FF {
                    self.scratch.gate_up.swap(i, N_FF + i);
                }
            }
            situ(
                &self.scratch.gate_up[..N_FF],
                &self.scratch.gate_up[N_FF..],
                &mut self.scratch.ff,
            );
            let down = self
                .model
                .expert(&format!("blk.{phys}.ffn_down_exps.weight"), index)?;
            timed_matvec(down, &self.scratch.ff, &mut self.scratch.expert)
                .map_err(|e| e.to_string())?;
            for i in 0..N_EMBD {
                let value = self.scratch.expert[i];
                self.scratch.moe[i] += weight * value;
            }
        }
        Ok(())
    }

    fn output_head(&mut self, blocks: &[Vec<f32>]) -> Result<(), String> {
        let query = self.model.f32("output_res_query.weight")?;
        let mixed = mix(blocks, &self.scratch.hidden, query, 1);
        self.scratch.a.copy_from_slice(&mixed);
        let norm = self.model.f32("output_norm.weight")?;
        rms_weight_inplace(&mut self.scratch.a, norm, EPS);
        let (bytes, kind, _) = self.model.tensor("output.weight")?;
        let row_bytes = kind
            .row_bytes(N_EMBD)
            .ok_or("output row is not a whole number of blocks")?;
        let rows = self.model.vocab_rows;
        let matrix = Matrix::new(kind, rows, N_EMBD, &bytes[..row_bytes * rows])
            .map_err(|e| format!("output.weight: {e}"))?;
        let input = self.scratch.a.clone();
        timed_matvec(matrix, &input, &mut self.logits).map_err(|e| e.to_string())?;
        for logit in &mut self.logits {
            *logit = SOFTCAP * (*logit / SOFTCAP).tanh();
        }
        Ok(())
    }
}

impl Scratch {
    fn new() -> Self {
        Self {
            hidden: vec![0.0; N_EMBD],
            saved: vec![0.0; N_EMBD],
            a: vec![0.0; N_EMBD],
            b: vec![0.0; N_EMBD],
            c: vec![0.0; N_EMBD],
            q: vec![0.0; ATTN_Q],
            k: vec![0.0; KV_CH],
            v: vec![0.0; KV_CH],
            r: vec![0.0; N_REL * N_HEAD],
            gate: vec![0.0; ATTN_Q],
            attn: vec![0.0; N_EMBD],
            cat: vec![0.0; 2 * N_EMBD],
            rank: vec![0.0; RANK],
            gain: vec![0.0; N_EMBD],
            forget: vec![0.0; N_EMBD],
            router: vec![0.0; N_EXPERT],
            select: vec![0.0; N_EXPERT],
            gate_up: vec![0.0; 2 * N_FF],
            ff: vec![0.0; N_FF],
            expert: vec![0.0; N_EMBD],
            moe: vec![0.0; N_EMBD],
            taps: vec![0.0; N_CONV * N_KV],
        }
    }
}

pub fn generate(
    path: &str,
    tokens: &[u32],
    n_predict: usize,
    context: usize,
    ignore_eos: bool,
    top: usize,
) -> Result<GenerateReport, String> {
    if tokens.is_empty() {
        return Err("token list is empty".into());
    }
    if tokens.len() + n_predict > context {
        return Err(format!(
            "prompt {} plus {n_predict} tokens does not fit context {context}",
            tokens.len()
        ));
    }
    let model = InklingModel::open(path)?;
    let eos = model.eos();
    let mut session = InklingSession::new(model, context)?;
    let prompt_start = Instant::now();
    for &token in tokens {
        session.forward(token)?;
    }
    let prompt_secs = prompt_start.elapsed().as_secs_f64();
    let prompt_top = if top == 0 {
        Vec::new()
    } else {
        top_n(session.logits(), top)
    };
    let mut generated = Vec::with_capacity(n_predict);
    let show_top2 = std::env::var_os("KLLM_INKLING_TOP2").is_some();
    let gen_start = Instant::now();
    for _ in 0..n_predict {
        if show_top2 {
            let (best, second) = top2(session.logits());
            eprintln!(
                "top2 {}:{} second {}:{} gap {:.4}",
                best.0,
                best.1,
                second.0,
                second.1,
                best.1 - second.1
            );
        }
        let next = argmax(session.logits()) as u32;
        generated.push(next);
        if !ignore_eos && next == eos {
            break;
        }
        session.forward(next)?;
    }
    let gen_secs = gen_start.elapsed().as_secs_f64();
    dump_profile();
    Ok(GenerateReport {
        prompt_tokens: tokens.len(),
        prompt_secs,
        generated,
        gen_secs,
        prompt_top,
    })
}

fn expect_u64(info: &GgufInfo, key: &str, expected: u64) -> Result<(), String> {
    let value = info
        .get(key)
        .and_then(Value::as_u64)
        .ok_or_else(|| format!("missing or non-integer {key}"))?;
    if value != expected {
        return Err(format!("{key} is {value}, this runner expects {expected}"));
    }
    Ok(())
}

struct MatvecProfile {
    ready: AtomicBool,
    on: AtomicBool,
    q2: AtomicU64,
    q3: AtomicU64,
    q4: AtomicU64,
    q6: AtomicU64,
    other: AtomicU64,
    attn: AtomicU64,
    calls: AtomicU64,
}

static MATVEC_PROFILE: MatvecProfile = MatvecProfile {
    ready: AtomicBool::new(false),
    on: AtomicBool::new(false),
    q2: AtomicU64::new(0),
    q3: AtomicU64::new(0),
    q4: AtomicU64::new(0),
    q6: AtomicU64::new(0),
    other: AtomicU64::new(0),
    attn: AtomicU64::new(0),
    calls: AtomicU64::new(0),
};

type ShapeProfile = std::collections::BTreeMap<(u32, usize, usize), (u64, u64, u64)>;
static SHAPE_PROFILE: OnceLock<Mutex<ShapeProfile>> = OnceLock::new();

fn profiling() -> bool {
    if MATVEC_PROFILE.ready.load(Ordering::Relaxed) {
        return MATVEC_PROFILE.on.load(Ordering::Relaxed);
    }
    let on = std::env::var_os("KLLM_INKLING_PROFILE").is_some();
    MATVEC_PROFILE.on.store(on, Ordering::Relaxed);
    MATVEC_PROFILE.ready.store(true, Ordering::Relaxed);
    on
}

fn timed_matvec(
    matrix: Matrix<'_>,
    input: &[f32],
    output: &mut [f32],
) -> Result<(), crate::backend::BackendError> {
    if !profiling() {
        return CpuBackend.matvec(matrix, input, output);
    }
    let started = Instant::now();
    let result = CpuBackend.matvec(matrix, input, output);
    let ns = started.elapsed().as_nanos() as u64;
    let slot = match matrix.kind {
        GgmlType::Q2K => &MATVEC_PROFILE.q2,
        GgmlType::Q3K => &MATVEC_PROFILE.q3,
        GgmlType::Q4_0 => &MATVEC_PROFILE.q4,
        GgmlType::Q6K => &MATVEC_PROFILE.q6,
        _ => &MATVEC_PROFILE.other,
    };
    slot.fetch_add(ns, Ordering::Relaxed);
    MATVEC_PROFILE.calls.fetch_add(1, Ordering::Relaxed);
    let mut shapes = SHAPE_PROFILE
        .get_or_init(|| Mutex::new(ShapeProfile::new()))
        .lock()
        .unwrap();
    let totals = shapes
        .entry((matrix.kind.id(), matrix.rows, matrix.cols))
        .or_insert((0, 0, 0));
    totals.0 += 1;
    totals.1 += ns;
    totals.2 += matrix.data.len() as u64;
    result
}

fn dump_profile() {
    if !profiling() {
        return;
    }
    let ms = |n: u64| n as f64 / 1.0e6;
    eprintln!(
        "profile calls {} q2 {:.1} ms q3 {:.1} ms q4 {:.1} ms q6 {:.1} ms other {:.1} ms attn {:.1} ms",
        MATVEC_PROFILE.calls.load(Ordering::Relaxed),
        ms(MATVEC_PROFILE.q2.load(Ordering::Relaxed)),
        ms(MATVEC_PROFILE.q3.load(Ordering::Relaxed)),
        ms(MATVEC_PROFILE.q4.load(Ordering::Relaxed)),
        ms(MATVEC_PROFILE.q6.load(Ordering::Relaxed)),
        ms(MATVEC_PROFILE.other.load(Ordering::Relaxed)),
        ms(MATVEC_PROFILE.attn.load(Ordering::Relaxed)),
    );
    if let Some(shapes) = SHAPE_PROFILE.get() {
        let mut rows: Vec<_> = shapes
            .lock()
            .unwrap()
            .iter()
            .map(|(k, v)| (*k, *v))
            .collect();
        rows.sort_unstable_by_key(|(_, (_, ns, _))| std::cmp::Reverse(*ns));
        for ((kind, matrix_rows, cols), (calls, ns, bytes)) in rows {
            let kind = GgmlType::from_id(kind).unwrap();
            let gb_s = bytes as f64 / ns as f64;
            eprintln!(
                "profile shape {:5} {matrix_rows}x{cols} calls {calls} {:.1} ms {:.2} GB/s",
                kind.name(),
                ms(ns),
                gb_s,
            );
        }
    }
}

fn matvec(
    model: &InklingModel,
    name: &str,
    input: &[f32],
    output: &mut [f32],
) -> Result<(), String> {
    let matrix = model.matrix(name)?;
    timed_matvec(matrix, input, output).map_err(|e| format!("{name}: {e}"))
}

fn copy_queries(mixed: &[f32], nq: usize, scratch: &mut Scratch) {
    scratch.a.copy_from_slice(&mixed[..N_EMBD]);
    if nq == 1 {
        scratch.b.copy_from_slice(&scratch.a);
        scratch.c.copy_from_slice(&scratch.a);
    } else {
        scratch.b.copy_from_slice(&mixed[N_EMBD..2 * N_EMBD]);
        scratch.c.copy_from_slice(&mixed[2 * N_EMBD..3 * N_EMBD]);
    }
}

/// `(1 - forget) * cur + gain * message`, with both gates from the
/// concatenated RMSNorm of `cur` and `message`. Writes the Q, K, V, or FFN
/// input back into `scratch.a/b/c` via `out_slot`.
fn apply_control(
    model: &InklingModel,
    phys: usize,
    which: &str,
    cur: &[f32],
    message: &[f32],
    scratch: &mut Scratch,
) -> Result<(), String> {
    rms_into(cur, MIX_EPS, &mut scratch.cat[..N_EMBD]);
    rms_into(message, MIX_EPS, &mut scratch.cat[N_EMBD..]);
    let down = model.matrix(&format!("blk.{phys}.loop_{which}_ctrl_down.weight"))?;
    timed_matvec(down, &scratch.cat, &mut scratch.rank).map_err(|e| e.to_string())?;
    let gain_w = model.matrix(&format!("blk.{phys}.loop_{which}_ctrl_gain.weight"))?;
    timed_matvec(gain_w, &scratch.rank, &mut scratch.gain).map_err(|e| e.to_string())?;
    let forget_w = model.matrix(&format!("blk.{phys}.loop_{which}_ctrl_forget.weight"))?;
    timed_matvec(forget_w, &scratch.rank, &mut scratch.forget).map_err(|e| e.to_string())?;
    let mut mixed = vec![0.0; N_EMBD];
    for i in 0..N_EMBD {
        let gain = scratch.gain[i].tanh();
        let forget = scratch.forget[i].tanh();
        mixed[i] = (1.0 - forget) * cur[i] + gain * message[i];
    }
    match which {
        "q" | "ffn" => scratch.a.copy_from_slice(&mixed),
        "k" => scratch.b.copy_from_slice(&mixed),
        "v" => scratch.c.copy_from_slice(&mixed),
        _ => return Err(format!("unknown controller {which}")),
    }
    Ok(())
}

fn mix(blocks: &[Vec<f32>], cur: &[f32], queries: &[f32], n_queries: usize) -> Vec<f32> {
    let mut states: Vec<Vec<f32>> = Vec::with_capacity(blocks.len() + 1);
    states.extend(blocks.iter().cloned());
    states.push(cur.to_vec());
    for state in &mut states {
        rms_inplace(state, MIX_EPS);
    }
    let scale = 1.0 / (N_EMBD as f32).sqrt();
    let mut out = vec![0.0; N_EMBD * n_queries];
    let mut scores = vec![0.0; states.len()];
    for q in 0..n_queries {
        let query = &queries[q * N_EMBD..(q + 1) * N_EMBD];
        for (score, state) in scores.iter_mut().zip(&states) {
            *score = dot(state, query) * scale;
        }
        softmax(&mut scores);
        let dest = &mut out[q * N_EMBD..(q + 1) * N_EMBD];
        dest.fill(0.0);
        for (state, weight) in states.iter().zip(&scores) {
            for (d, value) in dest.iter_mut().zip(state) {
                *d += weight * value;
            }
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn attend(
    q: &[f32],
    k_new: &[f32],
    v_new: &[f32],
    r: &[f32],
    sinks: &[f32],
    rel_bias: &[f32],
    k_cache: &mut [f32],
    v_cache: &mut [f32],
    slot: usize,
    pos: usize,
    context: usize,
    swa: bool,
    out: &mut [f32],
) {
    let started = profiling().then(Instant::now);
    // One head's history is a contiguous run. Decode reads every live key
    // and writes one token, so the cache is head-major rather than token-major.
    for kv in 0..N_KV {
        let at = ((slot * N_KV + kv) * context + pos) * HEAD_DIM;
        let src = kv * HEAD_DIM;
        k_cache[at..at + HEAD_DIM].copy_from_slice(&k_new[src..src + HEAD_DIM]);
        v_cache[at..at + HEAD_DIM].copy_from_slice(&v_new[src..src + HEAD_DIM]);
    }
    out.fill(0.0);
    // Sliding layers only score the last SWA positions. Positions before that
    // used to become -inf and drop out of softmax; skipping them is the same
    // sum. The current position is always inside the window.
    let start = if swa { pos.saturating_sub(SWA - 1) } else { 0 };
    let span = pos - start + 1;
    // A short window is cheaper on one core than a pool wakeup. Forty-eight
    // of those wakeups per token was visible at context 512.
    let parallel = span >= 256 && crate::pool::global().threads() > 1;
    let workers = if parallel {
        crate::pool::global().threads()
    } else {
        1
    };
    let mut scores = vec![0.0f32; workers * (span + 1)];
    let stride = span + 1;
    let q_ptr = q.as_ptr() as usize;
    let r_ptr = r.as_ptr() as usize;
    let sink_ptr = sinks.as_ptr() as usize;
    let bias_ptr = rel_bias.as_ptr() as usize;
    let bias_len = rel_bias.len();
    let k_ptr = k_cache.as_ptr() as usize;
    let v_ptr = v_cache.as_ptr() as usize;
    let out_ptr = out.as_mut_ptr() as usize;
    let scores_ptr = scores.as_mut_ptr() as usize;
    if parallel {
        crate::pool::global().for_each_on(N_HEAD, move |worker, h| unsafe {
            attend_head(
                q_ptr, r_ptr, sink_ptr, bias_ptr, bias_len, k_ptr, v_ptr, out_ptr, scores_ptr, h,
                worker, slot, pos, start, span, stride, context,
            );
        });
    } else {
        for h in 0..N_HEAD {
            unsafe {
                attend_head(
                    q_ptr, r_ptr, sink_ptr, bias_ptr, bias_len, k_ptr, v_ptr, out_ptr, scores_ptr,
                    h, 0, slot, pos, start, span, stride, context,
                );
            }
        }
    }
    if let Some(started) = started {
        MATVEC_PROFILE
            .attn
            .fetch_add(started.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }
}

#[allow(clippy::too_many_arguments)]
fn attend_q8(
    q: &[f32],
    k_new: &[f32],
    v_new: &[f32],
    r: &[f32],
    sinks: &[f32],
    rel_bias: &[f32],
    k_cache: &mut Q8KvCache,
    v_cache: &mut Q8KvCache,
    slot: usize,
    pos: usize,
    swa: bool,
    out: &mut [f32],
) {
    let started = profiling().then(Instant::now);
    k_cache.store(slot, pos, k_new);
    v_cache.store(slot, pos, v_new);
    out.fill(0.0);
    let start = if swa { pos.saturating_sub(SWA - 1) } else { 0 };
    let span = pos - start + 1;
    let workers = crate::pool::global().threads().max(1);
    let mut scores = vec![0.0f32; workers * (span + 1)];
    let stride = span + 1;
    let q_ptr = q.as_ptr() as usize;
    let r_ptr = r.as_ptr() as usize;
    let sink_ptr = sinks.as_ptr() as usize;
    let bias_ptr = rel_bias.as_ptr() as usize;
    let bias_len = rel_bias.len();
    let k_ptr = k_cache.data.as_ptr() as usize;
    let ks_ptr = k_cache.scales.as_ptr() as usize;
    let v_ptr = v_cache.data.as_ptr() as usize;
    let vs_ptr = v_cache.scales.as_ptr() as usize;
    let offset = k_cache.slot_offsets[slot];
    let cap = k_cache.slot_caps[slot];
    let out_ptr = out.as_mut_ptr() as usize;
    let scores_ptr = scores.as_mut_ptr() as usize;
    crate::pool::global().for_each_on(N_HEAD, move |worker, h| unsafe {
        attend_q8_head(
            q_ptr, r_ptr, sink_ptr, bias_ptr, bias_len, k_ptr, ks_ptr, v_ptr, vs_ptr, out_ptr,
            scores_ptr, h, worker, pos, start, span, stride, offset, cap,
        );
    });
    if let Some(started) = started {
        MATVEC_PROFILE
            .attn
            .fetch_add(started.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }
}

fn srht_sign(i: usize) -> f32 {
    let mut z = (i as u64).wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    if (z ^ (z >> 31)) & 1 == 0 {
        1.0
    } else {
        -1.0
    }
}

fn hadamard_inplace(values: &mut [f32; HEAD_DIM]) {
    let mut width = 1;
    while width < HEAD_DIM {
        for base in (0..HEAD_DIM).step_by(width * 2) {
            for i in 0..width {
                let a = values[base + i];
                let b = values[base + width + i];
                values[base + i] = a + b;
                values[base + width + i] = a - b;
            }
        }
        width *= 2;
    }
}

fn srht_forward(values: &mut [f32; HEAD_DIM]) {
    for (i, value) in values.iter_mut().enumerate() {
        *value *= srht_sign(i);
    }
    hadamard_inplace(values);
    let scale = 1.0 / (HEAD_DIM as f32).sqrt();
    for value in values {
        *value *= scale;
    }
}

fn srht_inverse(values: &mut [f32; HEAD_DIM]) {
    hadamard_inplace(values);
    let scale = 1.0 / (HEAD_DIM as f32).sqrt();
    for (i, value) in values.iter_mut().enumerate() {
        *value *= scale * srht_sign(i);
    }
}

fn lm2_code(value: f32) -> u8 {
    let edge = (LM2[0] + LM2[1]).abs() * 0.5;
    if value < -edge {
        0
    } else if value < 0.0 {
        1
    } else if value < edge {
        2
    } else {
        3
    }
}

fn pack_lm2(values: &[f32; HEAD_DIM], scale: f32, packed: &mut [u8]) {
    for (i, byte) in packed.iter_mut().enumerate() {
        let at = i * 4;
        *byte = lm2_code(values[at] / scale)
            | (lm2_code(values[at + 1] / scale) << 2)
            | (lm2_code(values[at + 2] / scale) << 4)
            | (lm2_code(values[at + 3] / scale) << 6);
    }
}

fn dot_lm2(query: &[f32; HEAD_DIM], packed: &[u8], scale: f32) -> f32 {
    let mut sum = 0.0f32;
    for (i, &byte) in packed.iter().enumerate() {
        let at = i * 4;
        sum += query[at] * LM2[(byte & 3) as usize]
            + query[at + 1] * LM2[((byte >> 2) & 3) as usize]
            + query[at + 2] * LM2[((byte >> 4) & 3) as usize]
            + query[at + 3] * LM2[(byte >> 6) as usize];
    }
    sum * scale
}

fn axpy_lm2(out: &mut [f32; HEAD_DIM], packed: &[u8], scale: f32) {
    for (i, &byte) in packed.iter().enumerate() {
        let at = i * 4;
        out[at] += scale * LM2[(byte & 3) as usize];
        out[at + 1] += scale * LM2[((byte >> 2) & 3) as usize];
        out[at + 2] += scale * LM2[((byte >> 4) & 3) as usize];
        out[at + 3] += scale * LM2[(byte >> 6) as usize];
    }
}

#[allow(clippy::too_many_arguments)]
fn attend_q2(
    q: &[f32],
    k_new: &[f32],
    v_new: &[f32],
    r: &[f32],
    sinks: &[f32],
    rel_bias: &[f32],
    k_cache: &mut Q2KvCache,
    v_cache: &mut Q2KvCache,
    slot: usize,
    pos: usize,
    swa: bool,
    out: &mut [f32],
) {
    if swa {
        attend_q8(
            q,
            k_new,
            v_new,
            r,
            sinks,
            rel_bias,
            &mut k_cache.recent,
            &mut v_cache.recent,
            slot,
            pos,
            true,
            out,
        );
        return;
    }
    let started = profiling().then(Instant::now);
    k_cache.store(slot, pos, k_new, false);
    v_cache.store(slot, pos, v_new, false);
    out.fill(0.0);
    let span = pos + 1;
    let recent_start = span.saturating_sub(SWA);
    let workers = crate::pool::global().threads().max(1);
    let mut scores = vec![0.0f32; workers * (span + 1)];
    let stride = span + 1;

    let q_ptr = q.as_ptr() as usize;
    let r_ptr = r.as_ptr() as usize;
    let sink_ptr = sinks.as_ptr() as usize;
    let bias_ptr = rel_bias.as_ptr() as usize;
    let bias_len = rel_bias.len();
    let kd_ptr = k_cache.data.as_ptr() as usize;
    let ks_ptr = k_cache.scales.as_ref().unwrap().as_ptr() as usize;
    let vd_ptr = v_cache.data.as_ptr() as usize;
    let krd_ptr = k_cache.recent.data.as_ptr() as usize;
    let krs_ptr = k_cache.recent.scales.as_ptr() as usize;
    let vrd_ptr = v_cache.recent.data.as_ptr() as usize;
    let vrs_ptr = v_cache.recent.scales.as_ptr() as usize;
    let q2_offset = k_cache.slot_offsets[slot];
    let q2_cap = k_cache.slot_caps[slot];
    let recent_offset = k_cache.recent.slot_offsets[slot];
    let recent_cap = k_cache.recent.slot_caps[slot];
    let out_ptr = out.as_mut_ptr() as usize;
    let scores_ptr = scores.as_mut_ptr() as usize;

    crate::pool::global().for_each_on(N_HEAD, move |worker, h| unsafe {
        let query = std::slice::from_raw_parts((q_ptr as *const f32).add(h * HEAD_DIM), HEAD_DIM);
        let rh = std::slice::from_raw_parts((r_ptr as *const f32).add(h * N_REL), N_REL);
        let rel_bias = std::slice::from_raw_parts(bias_ptr as *const f32, bias_len);
        let sink = *((sink_ptr as *const f32).add(h));
        let head_scores =
            std::slice::from_raw_parts_mut((scores_ptr as *mut f32).add(worker * stride), stride);
        let kv_head = h / GROUP;
        let mut rotated_q = [0.0f32; HEAD_DIM];
        rotated_q.copy_from_slice(query);
        srht_forward(&mut rotated_q);
        let attn_scale = 1.0 / (HEAD_DIM as f32).sqrt();

        for j in 0..recent_start {
            let vector = q2_offset + kv_head * q2_cap + j;
            let packed =
                std::slice::from_raw_parts((kd_ptr as *const u8).add(vector * Q2_BYTES), Q2_BYTES);
            let scale = f16_to_f32(*((ks_ptr as *const u16).add(vector)));
            head_scores[j] = dot_lm2(&rotated_q, packed, scale) * attn_scale - sink;
        }
        for j in recent_start..=pos {
            let vector = recent_offset + kv_head * recent_cap + j % recent_cap;
            let key =
                std::slice::from_raw_parts((krd_ptr as *const i8).add(vector * HEAD_DIM), HEAD_DIM);
            let scale = *((krs_ptr as *const f32).add(vector));
            let dot: f32 = query.iter().zip(key).map(|(&a, &b)| a * b as f32).sum();
            head_scores[j] = dot * scale * attn_scale + relative_bias(rh, rel_bias, pos - j) - sink;
        }
        head_scores[span] = 0.0;
        softmax(&mut head_scores[..=span]);

        let mut far = [0.0f32; HEAD_DIM];
        for j in 0..recent_start {
            let weight = head_scores[j];
            if weight == 0.0 {
                continue;
            }
            let vector = q2_offset + kv_head * q2_cap + j;
            let packed =
                std::slice::from_raw_parts((vd_ptr as *const u8).add(vector * Q2_BYTES), Q2_BYTES);
            axpy_lm2(&mut far, packed, weight);
        }
        srht_inverse(&mut far);
        let dest =
            std::slice::from_raw_parts_mut((out_ptr as *mut f32).add(h * HEAD_DIM), HEAD_DIM);
        dest.copy_from_slice(&far);
        for j in recent_start..=pos {
            let weight = head_scores[j];
            if weight == 0.0 {
                continue;
            }
            let vector = recent_offset + kv_head * recent_cap + j % recent_cap;
            let value =
                std::slice::from_raw_parts((vrd_ptr as *const i8).add(vector * HEAD_DIM), HEAD_DIM);
            let scale = weight * *((vrs_ptr as *const f32).add(vector));
            for (d, &v) in dest.iter_mut().zip(value) {
                *d += scale * v as f32;
            }
        }
    });
    if let Some(started) = started {
        MATVEC_PROFILE
            .attn
            .fetch_add(started.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }
}

#[allow(clippy::too_many_arguments)]
#[allow(unsafe_op_in_unsafe_fn)]
unsafe fn attend_q8_head(
    q_ptr: usize,
    r_ptr: usize,
    sink_ptr: usize,
    bias_ptr: usize,
    bias_len: usize,
    k_ptr: usize,
    ks_ptr: usize,
    v_ptr: usize,
    vs_ptr: usize,
    out_ptr: usize,
    scores_ptr: usize,
    h: usize,
    worker: usize,
    pos: usize,
    start: usize,
    span: usize,
    stride: usize,
    offset: usize,
    cap: usize,
) {
    let qh = std::slice::from_raw_parts((q_ptr as *const f32).add(h * HEAD_DIM), HEAD_DIM);
    let rh = std::slice::from_raw_parts((r_ptr as *const f32).add(h * N_REL), N_REL);
    let sinks = std::slice::from_raw_parts(sink_ptr as *const f32, N_HEAD);
    let rel_bias = std::slice::from_raw_parts(bias_ptr as *const f32, bias_len);
    let dest = std::slice::from_raw_parts_mut((out_ptr as *mut f32).add(h * HEAD_DIM), HEAD_DIM);
    let scores =
        std::slice::from_raw_parts_mut((scores_ptr as *mut f32).add(worker * stride), stride);
    let kv_head = h / GROUP;
    let sink = sinks[h];
    let attn_scale = 1.0 / (HEAD_DIM as f32).sqrt();
    for (i, j) in (start..=pos).enumerate() {
        let vector = offset + kv_head * cap + j % cap;
        let at = vector * HEAD_DIM;
        let scale = *(ks_ptr as *const f32).add(vector);
        let dot_qk = if avx_f32_ready() {
            dot128_q8_avx(qh.as_ptr(), (k_ptr as *const i8).add(at), scale)
        } else {
            let key = std::slice::from_raw_parts((k_ptr as *const i8).add(at), HEAD_DIM);
            qh.iter()
                .zip(key)
                .map(|(&a, &b)| a * b as f32 * scale)
                .sum()
        };
        let bias = relative_bias(rh, rel_bias, pos - j) - sink;
        scores[i] = dot_qk * attn_scale + bias;
    }
    scores[span] = 0.0;
    softmax(&mut scores[..=span]);
    for (i, j) in (start..=pos).enumerate() {
        let weight = scores[i];
        if weight == 0.0 {
            continue;
        }
        let vector = offset + kv_head * cap + j % cap;
        let at = vector * HEAD_DIM;
        let scale = *(vs_ptr as *const f32).add(vector);
        if avx_f32_ready() {
            axpy128_q8_avx(
                dest.as_mut_ptr(),
                (v_ptr as *const i8).add(at),
                weight * scale,
            );
        } else {
            let value = std::slice::from_raw_parts((v_ptr as *const i8).add(at), HEAD_DIM);
            for (d, &v) in dest.iter_mut().zip(value) {
                *d += weight * scale * v as f32;
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(unsafe_op_in_unsafe_fn)]
unsafe fn dot128_q8_avx(a: *const f32, b: *const i8, scale: f32) -> f32 {
    use std::arch::x86_64::*;
    let scale = _mm256_set1_ps(scale);
    let mut acc0 = _mm256_setzero_pd();
    let mut acc1 = _mm256_setzero_pd();
    let mut i = 0;
    while i < HEAD_DIM {
        let packed = _mm_loadl_epi64(b.add(i).cast::<__m128i>());
        let ints = _mm256_cvtepi8_epi32(packed);
        let values = _mm256_mul_ps(_mm256_cvtepi32_ps(ints), scale);
        let prod = _mm256_mul_ps(_mm256_loadu_ps(a.add(i)), values);
        acc0 = _mm256_add_pd(acc0, _mm256_cvtps_pd(_mm256_castps256_ps128(prod)));
        acc1 = _mm256_add_pd(acc1, _mm256_cvtps_pd(_mm256_extractf128_ps(prod, 1)));
        i += 8;
    }
    let acc = _mm256_add_pd(acc0, acc1);
    let s = _mm_add_pd(_mm256_castpd256_pd128(acc), _mm256_extractf128_pd(acc, 1));
    let s = _mm_hadd_pd(s, s);
    _mm_cvtsd_f64(s) as f32
}

#[cfg(not(target_arch = "x86_64"))]
unsafe fn dot128_q8_avx(_a: *const f32, _b: *const i8, _scale: f32) -> f32 {
    0.0
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(unsafe_op_in_unsafe_fn)]
unsafe fn axpy128_q8_avx(y: *mut f32, x: *const i8, scale: f32) {
    use std::arch::x86_64::*;
    let scale = _mm256_set1_ps(scale);
    let mut i = 0;
    while i < HEAD_DIM {
        let packed = _mm_loadl_epi64(x.add(i).cast::<__m128i>());
        let ints = _mm256_cvtepi8_epi32(packed);
        let values = _mm256_mul_ps(_mm256_cvtepi32_ps(ints), scale);
        let acc = _mm256_add_ps(_mm256_loadu_ps(y.add(i)), values);
        _mm256_storeu_ps(y.add(i), acc);
        i += 8;
    }
}

#[cfg(not(target_arch = "x86_64"))]
unsafe fn axpy128_q8_avx(_y: *mut f32, _x: *const i8, _scale: f32) {}

/// Score one query head and mix its values. `worker` owns `scores` row
/// `worker`, and no other worker writes that row or this head's output.
#[allow(clippy::too_many_arguments)]
#[allow(unsafe_op_in_unsafe_fn)]
unsafe fn attend_head(
    q_ptr: usize,
    r_ptr: usize,
    sink_ptr: usize,
    bias_ptr: usize,
    bias_len: usize,
    k_ptr: usize,
    v_ptr: usize,
    out_ptr: usize,
    scores_ptr: usize,
    h: usize,
    worker: usize,
    slot: usize,
    pos: usize,
    start: usize,
    span: usize,
    stride: usize,
    context: usize,
) {
    let qh = std::slice::from_raw_parts((q_ptr as *const f32).add(h * HEAD_DIM), HEAD_DIM);
    let rh = std::slice::from_raw_parts((r_ptr as *const f32).add(h * N_REL), N_REL);
    let sinks = std::slice::from_raw_parts(sink_ptr as *const f32, N_HEAD);
    let rel_bias = std::slice::from_raw_parts(bias_ptr as *const f32, bias_len);
    let k_cache =
        std::slice::from_raw_parts(k_ptr as *const f32, (slot + 1) * N_KV * context * HEAD_DIM);
    let v_cache =
        std::slice::from_raw_parts(v_ptr as *const f32, (slot + 1) * N_KV * context * HEAD_DIM);
    let dest = std::slice::from_raw_parts_mut((out_ptr as *mut f32).add(h * HEAD_DIM), HEAD_DIM);
    let scores =
        std::slice::from_raw_parts_mut((scores_ptr as *mut f32).add(worker * stride), stride);
    let kv_head = h / GROUP;
    let sink = sinks[h];
    let attn_scale = 1.0 / (HEAD_DIM as f32).sqrt();
    let avx = avx_f32_ready();
    for (i, j) in (start..=pos).enumerate() {
        let distance = pos - j;
        let k_at = ((slot * N_KV + kv_head) * context + j) * HEAD_DIM;
        let dot_qk = if avx {
            dot128_avx(qh.as_ptr(), k_cache.as_ptr().add(k_at))
        } else {
            dot(qh, &k_cache[k_at..k_at + HEAD_DIM])
        };
        let bias = relative_bias(rh, rel_bias, distance) - sink;
        scores[i] = dot_qk * attn_scale + bias;
    }
    // The per-query sink was subtracted from every real logit. A zero extra
    // logit is the sink key, and it contributes no value.
    scores[span] = 0.0;
    softmax(&mut scores[..=span]);
    for (i, j) in (start..=pos).enumerate() {
        let weight = scores[i];
        if weight == 0.0 {
            continue;
        }
        let v_at = ((slot * N_KV + kv_head) * context + j) * HEAD_DIM;
        if avx {
            axpy128(dest.as_mut_ptr(), v_cache.as_ptr().add(v_at), weight);
        } else {
            let value = &v_cache[v_at..v_at + HEAD_DIM];
            for (d, v) in dest.iter_mut().zip(value) {
                *d += weight * v;
            }
        }
    }
}

fn avx_f32_ready() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(unsafe_op_in_unsafe_fn)]
unsafe fn dot128_avx(a: *const f32, b: *const f32) -> f32 {
    use std::arch::x86_64::*;
    // Products stay f32, so each lane matches the scalar multiply. The sum is
    // f64: four f32 accumulators were enough to cross a 0.17 logit tie.
    let mut acc0 = _mm256_setzero_pd();
    let mut acc1 = _mm256_setzero_pd();
    let mut i = 0;
    while i < HEAD_DIM {
        let prod = _mm256_mul_ps(_mm256_loadu_ps(a.add(i)), _mm256_loadu_ps(b.add(i)));
        let lo = _mm256_cvtps_pd(_mm256_castps256_ps128(prod));
        let hi = _mm256_cvtps_pd(_mm256_extractf128_ps(prod, 1));
        acc0 = _mm256_add_pd(acc0, lo);
        acc1 = _mm256_add_pd(acc1, hi);
        i += 8;
    }
    let acc = _mm256_add_pd(acc0, acc1);
    let lo = _mm256_castpd256_pd128(acc);
    let hi = _mm256_extractf128_pd(acc, 1);
    let s = _mm_add_pd(lo, hi);
    let s = _mm_hadd_pd(s, s);
    _mm_cvtsd_f64(s) as f32
}

#[cfg(not(target_arch = "x86_64"))]
unsafe fn dot128_avx(_a: *const f32, _b: *const f32) -> f32 {
    0.0
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(unsafe_op_in_unsafe_fn)]
unsafe fn axpy128(y: *mut f32, x: *const f32, weight: f32) {
    use std::arch::x86_64::*;
    let scale = _mm256_set1_ps(weight);
    let mut i = 0;
    while i < HEAD_DIM {
        let prod = _mm256_mul_ps(scale, _mm256_loadu_ps(x.add(i)));
        let acc = _mm256_add_ps(prod, _mm256_loadu_ps(y.add(i)));
        _mm256_storeu_ps(y.add(i), acc);
        i += 8;
    }
}

#[cfg(not(target_arch = "x86_64"))]
unsafe fn axpy128(_y: *mut f32, _x: *const f32, _weight: f32) {}

/// Token-major scalar attention. Tests use it as the reference the vector
/// path has to match. A sliding position outside the window is -inf and does
/// not change the softmax denominator.
#[cfg(test)]
fn attend_scalar(
    q: &[f32],
    k_new: &[f32],
    v_new: &[f32],
    r: &[f32],
    sinks: &[f32],
    rel_bias: &[f32],
    k_cache: &mut [f32],
    v_cache: &mut [f32],
    slot: usize,
    pos: usize,
    context: usize,
    swa: bool,
    out: &mut [f32],
) {
    let base = (slot * context + pos) * KV_CH;
    k_cache[base..base + KV_CH].copy_from_slice(k_new);
    v_cache[base..base + KV_CH].copy_from_slice(v_new);
    out.fill(0.0);
    let attn_scale = 1.0 / (HEAD_DIM as f32).sqrt();
    let mut scores = vec![0.0; pos + 2];
    for h in 0..N_HEAD {
        let qh = &q[h * HEAD_DIM..(h + 1) * HEAD_DIM];
        let rh = &r[h * N_REL..(h + 1) * N_REL];
        let kv_head = h / GROUP;
        let sink = sinks[h];
        for (j, score) in scores[..=pos].iter_mut().enumerate() {
            let distance = pos - j;
            if swa && distance >= SWA {
                *score = f32::NEG_INFINITY;
                continue;
            }
            let k_at = ((slot * context + j) * N_KV + kv_head) * HEAD_DIM;
            let dot_qk = dot(qh, &k_cache[k_at..k_at + HEAD_DIM]);
            let bias = relative_bias(rh, rel_bias, distance) - sink;
            *score = dot_qk * attn_scale + bias;
        }
        scores[pos + 1] = 0.0;
        softmax(&mut scores[..=pos + 1]);
        let dest = &mut out[h * HEAD_DIM..(h + 1) * HEAD_DIM];
        for (j, &weight) in scores[..=pos].iter().enumerate() {
            if weight == 0.0 {
                continue;
            }
            let v_at = ((slot * context + j) * N_KV + kv_head) * HEAD_DIM;
            let value = &v_cache[v_at..v_at + HEAD_DIM];
            for (d, v) in dest.iter_mut().zip(value) {
                *d += weight * v;
            }
        }
    }
}

/// Bucket `distance` when it falls inside the table, otherwise the padded
/// column, which is zero before the sink subtraction.
fn relative_bias(r_head: &[f32], table: &[f32], distance: usize) -> f32 {
    if distance >= REL_EXTENT {
        return 0.0;
    }
    let column = &table[distance * N_REL..(distance + 1) * N_REL];
    dot(r_head, column)
}

#[allow(clippy::too_many_arguments)]
fn convolve(
    state: &mut [f32],
    slot: usize,
    offset: usize,
    nch: usize,
    cur: &[f32],
    weight: &[f32],
    dynamic: Option<&[f32]>,
    out: &mut [f32],
) {
    let scale = if dynamic.is_some() {
        1.0 / 3.0
    } else {
        1.0 / 5.0_f32.sqrt()
    };
    for c in 0..nch {
        let mut acc = 0.0f32;
        for t in 0..HIST {
            let x = state[(slot * HIST + t) * CONV_CH + offset + c];
            acc += x * weight[t + N_CONV * c];
        }
        acc += cur[c] * weight[(N_CONV - 1) + N_CONV * c];
        out[c] = acc;
    }
    if let Some(taps) = dynamic {
        let per = nch / N_KV;
        for lag in 0..N_CONV {
            let time = N_CONV - 1 - lag;
            for head in 0..N_KV {
                let tap = taps[lag + N_CONV * head];
                for d in 0..per {
                    let c = head * per + d;
                    let x = if time < HIST {
                        state[(slot * HIST + time) * CONV_CH + offset + c]
                    } else {
                        cur[c]
                    };
                    out[c] += x * tap;
                }
            }
        }
    }
    for c in 0..nch {
        out[c] = (cur[c] + out[c]) * scale;
    }
    for c in 0..nch {
        for t in 0..HIST - 1 {
            let dst = (slot * HIST + t) * CONV_CH + offset + c;
            let src = (slot * HIST + t + 1) * CONV_CH + offset + c;
            state[dst] = state[src];
        }
        state[(slot * HIST + HIST - 1) * CONV_CH + offset + c] = cur[c];
    }
}

fn situ(gate: &[f32], up: &[f32], out: &mut [f32]) {
    for i in 0..gate.len() {
        let g = gate[i];
        let activated = SITU_BETA * (g / SITU_BETA).tanh() * sigmoid(g);
        let linear = SITU_LINEAR * (up[i] / SITU_LINEAR).tanh();
        out[i] = activated * linear;
    }
}

fn clip_heads(data: &mut [f32], n_head: usize, dim: usize, scale: Option<&[f32]>, threshold: f32) {
    for h in 0..n_head {
        let row = &mut data[h * dim..(h + 1) * dim];
        if let Some(scale) = scale {
            let weights = &scale[h * dim..(h + 1) * dim];
            for (value, weight) in row.iter_mut().zip(weights) {
                *value *= *weight;
            }
        }
        let mut sum = 0.0f64;
        for value in row.iter() {
            sum += f64::from(*value) * f64::from(*value);
        }
        let factor = (threshold / (sum.sqrt() as f32 + 1e-6)).clamp(0.0, 1.0);
        for value in row.iter_mut() {
            *value *= factor;
        }
    }
}

fn rms_heads(data: &mut [f32], n_head: usize, dim: usize, eps: f32) {
    for h in 0..n_head {
        rms_inplace(&mut data[h * dim..(h + 1) * dim], eps);
    }
}

fn rms_inplace(data: &mut [f32], eps: f32) {
    let mut sum = 0.0f64;
    for value in data.iter() {
        sum += f64::from(*value) * f64::from(*value);
    }
    let scale = (sum / data.len() as f64 + f64::from(eps)).sqrt().recip() as f32;
    for value in data {
        *value *= scale;
    }
}

fn rms_into(input: &[f32], eps: f32, output: &mut [f32]) {
    output.copy_from_slice(input);
    rms_inplace(output, eps);
}

fn rms_weight_inplace(data: &mut [f32], weight: &[f32], eps: f32) {
    rms_inplace(data, eps);
    for (value, weight) in data.iter_mut().zip(weight) {
        *value *= *weight;
    }
}

fn tau(pos: usize) -> f32 {
    let scaled = (pos as f32 + 1.0) / LOG_FLOOR;
    let clamped = if scaled < 1.0 { 1.0 } else { scaled };
    1.0 + LOG_ALPHA * clamped.ln()
}

fn sigmoid(x: f32) -> f32 {
    if x >= 0.0 {
        let z = (-x).exp();
        1.0 / (1.0 + z)
    } else {
        let z = x.exp();
        z / (1.0 + z)
    }
}

fn softmax(values: &mut [f32]) {
    let mut max = f32::NEG_INFINITY;
    for &value in values.iter() {
        if value > max {
            max = value;
        }
    }
    if !max.is_finite() {
        let uniform = 1.0 / values.len() as f32;
        values.fill(uniform);
        return;
    }
    let mut sum = 0.0f32;
    for value in values.iter_mut() {
        *value = (*value - max).exp();
        sum += *value;
    }
    let inv = 1.0 / sum;
    for value in values {
        *value *= inv;
    }
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    for i in 0..a.len() {
        sum += a[i] * b[i];
    }
    sum
}

fn topk(scores: &[f32], k: usize) -> Vec<usize> {
    let mut order: Vec<usize> = (0..scores.len()).collect();
    order.sort_by(|&left, &right| {
        scores[right]
            .total_cmp(&scores[left])
            .then(left.cmp(&right))
    });
    order.truncate(k);
    order
}

fn top2(values: &[f32]) -> ((u32, f32), (u32, f32)) {
    let mut best_i = 0u32;
    let mut second_i = 1u32;
    let mut best_v = f32::NEG_INFINITY;
    let mut second_v = f32::NEG_INFINITY;
    for (index, &value) in values.iter().enumerate() {
        let index = index as u32;
        if value > best_v {
            second_v = best_v;
            second_i = best_i;
            best_v = value;
            best_i = index;
        } else if value > second_v {
            second_v = value;
            second_i = index;
        }
    }
    ((best_i, best_v), (second_i, second_v))
}

fn argmax(values: &[f32]) -> usize {
    let mut best = 0usize;
    let mut best_value = f32::NEG_INFINITY;
    for (index, &value) in values.iter().enumerate() {
        if value > best_value {
            best_value = value;
            best = index;
        }
    }
    best
}

fn top_n(values: &[f32], n: usize) -> Vec<(u32, f32)> {
    let mut order = topk(values, n.min(values.len()));
    order
        .drain(..)
        .map(|index| (index as u32, values[index]))
        .collect()
}

const MIX_EPS: f32 = 1e-6;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tau_is_one_until_the_floor() {
        assert!((tau(0) - 1.0).abs() < 1e-6);
        assert!((tau(8191) - 1.0).abs() < 1e-5);
        assert!(tau(8192) > 1.0);
    }

    #[test]
    fn clip_shrinks_a_long_vector_and_keeps_a_short_one() {
        let mut row = vec![3.0; HEAD_DIM];
        clip_heads(&mut row, 1, HEAD_DIM, None, QK_CLIP);
        let norm = row.iter().map(|v| v * v).sum::<f32>().sqrt();
        assert!((norm - QK_CLIP).abs() < 1e-3, "norm {norm}");
        let mut short = vec![0.01; HEAD_DIM];
        let before = short.clone();
        clip_heads(&mut short, 1, HEAD_DIM, None, QK_CLIP);
        assert_eq!(short, before);
    }

    #[test]
    fn situ_matches_the_closed_form() {
        let gate = [4.0, -4.0];
        let up = [25.0, 0.0];
        let mut out = [0.0; 2];
        situ(&gate, &up, &mut out);
        let expect = |g: f32, u: f32| {
            (SITU_BETA * (g / SITU_BETA).tanh() * sigmoid(g))
                * (SITU_LINEAR * (u / SITU_LINEAR).tanh())
        };
        assert!((out[0] - expect(4.0, 25.0)).abs() < 1e-5);
        assert!((out[1] - expect(-4.0, 0.0)).abs() < 1e-5);
    }

    #[test]
    fn convolution_applies_the_newest_tap_to_the_current_token() {
        let mut state = vec![0.0; HIST * CONV_CH];
        let mut weight = vec![0.0; N_CONV * 2];
        // Two channels. weight[3] (newest) is 2 for channel 0 and 4 for channel 1.
        weight[N_CONV - 1] = 2.0;
        weight[(N_CONV - 1) + N_CONV] = 4.0;
        let cur = [1.0, 3.0];
        let mut out = [0.0; 8];
        convolve(&mut state, 0, 0, 2, &cur, &weight, None, &mut out);
        let scale = 1.0 / 5.0_f32.sqrt();
        assert!((out[0] - (1.0 + 2.0) * scale).abs() < 1e-5);
        assert!((out[1] - (3.0 + 12.0) * scale).abs() < 1e-5);
        // History now holds the current token in the newest slot.
        assert_eq!(state[(HIST - 1) * CONV_CH], 1.0);
        assert_eq!(state[(HIST - 1) * CONV_CH + 1], 3.0);
    }

    #[test]
    fn relative_bias_uses_the_zero_pad_past_the_table() {
        let mut table = vec![0.0; N_REL * REL_EXTENT];
        table[N_REL] = 1.0; // distance 1, first relative channel
        let mut r = [0.0; N_REL];
        r[0] = 3.0;
        assert!((relative_bias(&r, &table, 1) - 3.0).abs() < 1e-6);
        assert_eq!(relative_bias(&r, &table, REL_EXTENT), 0.0);
    }

    #[test]
    fn topk_breaks_ties_toward_the_lower_index() {
        let scores = [1.0, 5.0, 5.0, 0.0];
        assert_eq!(topk(&scores, 2), vec![1, 2]);
    }

    #[test]
    fn mix_is_a_softmax_over_depth() {
        let block = vec![1.0; N_EMBD];
        let cur = vec![0.0; N_EMBD];
        let mut query = vec![0.0; N_EMBD];
        query[0] = 1.0;
        let mixed = mix(&[block], &cur, &query, 1);
        // Both states are nonzero after RMSNorm, and the query prefers the
        // state with a larger first coordinate. The mix is finite and not a copy.
        assert!(mixed.iter().all(|v| v.is_finite()));
        assert!(mixed[0] > 0.0);
    }

    #[test]
    fn attend_matches_scalar_reference() {
        let mut seed = 0x1234_u64;
        let mut next = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            let bits = (seed >> 40) as u32;
            (bits as f32 / 4096.0) - 4.0
        };
        let bias_len = REL_EXTENT * N_REL;
        let rel_bias: Vec<f32> = (0..bias_len).map(|_| next() * 0.01).collect();
        for (context, steps, swa) in [
            (48usize, 40usize, false),
            (1280, 1100, true),
            (1280, 1100, false),
        ] {
            let cache = N_KV * context * HEAD_DIM;
            let mut k_fast = vec![0.0f32; cache];
            let mut v_fast = vec![0.0f32; cache];
            let mut k_slow = vec![0.0f32; cache];
            let mut v_slow = vec![0.0f32; cache];
            let mut out_fast = vec![0.0f32; N_HEAD * HEAD_DIM];
            let mut out_slow = vec![0.0f32; N_HEAD * HEAD_DIM];
            for pos in 0..steps {
                let q: Vec<f32> = (0..N_HEAD * HEAD_DIM).map(|_| next()).collect();
                let k: Vec<f32> = (0..N_KV * HEAD_DIM).map(|_| next()).collect();
                let v: Vec<f32> = (0..N_KV * HEAD_DIM).map(|_| next()).collect();
                let r: Vec<f32> = (0..N_HEAD * N_REL).map(|_| next() * 0.1).collect();
                let sinks: Vec<f32> = (0..N_HEAD).map(|_| next() * 0.05).collect();
                attend(
                    &q,
                    &k,
                    &v,
                    &r,
                    &sinks,
                    &rel_bias,
                    &mut k_fast,
                    &mut v_fast,
                    0,
                    pos,
                    context,
                    swa,
                    &mut out_fast,
                );
                attend_scalar(
                    &q,
                    &k,
                    &v,
                    &r,
                    &sinks,
                    &rel_bias,
                    &mut k_slow,
                    &mut v_slow,
                    0,
                    pos,
                    context,
                    swa,
                    &mut out_slow,
                );
                for (i, (a, b)) in out_fast.iter().zip(&out_slow).enumerate() {
                    let tol = 1e-4 * a.abs().max(b.abs()).max(1e-3);
                    assert!(
                        (a - b).abs() <= tol,
                        "swa {swa} pos {pos} dim {i}: {a} vs {b}"
                    );
                }
            }
        }
    }

    #[test]
    fn attend_long_window_is_faster_than_scalar() {
        if !avx_f32_ready() {
            return;
        }
        let context = 4096;
        let pos = 4095;
        let cache = N_KV * context * HEAD_DIM;
        let mut k_fast = vec![0.0f32; cache];
        let mut v_fast = vec![0.0f32; cache];
        let mut k_slow = vec![0.0f32; cache];
        let mut v_slow = vec![0.0f32; cache];
        let q = vec![0.02f32; N_HEAD * HEAD_DIM];
        let k = vec![0.02f32; N_KV * HEAD_DIM];
        let v = vec![0.02f32; N_KV * HEAD_DIM];
        let r = vec![0.01f32; N_HEAD * N_REL];
        let sinks = vec![0.0f32; N_HEAD];
        let rel_bias = vec![0.0f32; REL_EXTENT * N_REL];
        let mut out = vec![0.0f32; N_HEAD * HEAD_DIM];
        let mut bench = |swa: bool| {
            attend(
                &q,
                &k,
                &v,
                &r,
                &sinks,
                &rel_bias,
                &mut k_fast,
                &mut v_fast,
                0,
                pos,
                context,
                swa,
                &mut out,
            );
            let t = std::time::Instant::now();
            for _ in 0..4 {
                attend(
                    &q,
                    &k,
                    &v,
                    &r,
                    &sinks,
                    &rel_bias,
                    &mut k_fast,
                    &mut v_fast,
                    0,
                    pos,
                    context,
                    swa,
                    &mut out,
                );
            }
            let fast = t.elapsed().as_secs_f64() / 4.0;
            attend_scalar(
                &q,
                &k,
                &v,
                &r,
                &sinks,
                &rel_bias,
                &mut k_slow,
                &mut v_slow,
                0,
                pos,
                context,
                swa,
                &mut out,
            );
            let t = std::time::Instant::now();
            for _ in 0..2 {
                attend_scalar(
                    &q,
                    &k,
                    &v,
                    &r,
                    &sinks,
                    &rel_bias,
                    &mut k_slow,
                    &mut v_slow,
                    0,
                    pos,
                    context,
                    swa,
                    &mut out,
                );
            }
            let slow = t.elapsed().as_secs_f64() / 2.0;
            eprintln!(
                "attend swa={swa} pos={pos} fast {:.2} ms scalar {:.2} ms",
                fast * 1e3,
                slow * 1e3
            );
            assert!(fast < slow, "swa {swa}: fast {fast} scalar {slow}");
        };
        bench(true);
        bench(false);
    }

    #[test]
    fn q8_cache_bounds_sliding_slots_and_keeps_global_slots() {
        let mut pattern = [true; N_PHYS];
        pattern[0] = false;
        let context = 2048;
        let mut cache = Q8KvCache::new(context, &pattern);
        assert_eq!(cache.slot_caps[0], context);
        assert_eq!(cache.slot_caps[1], SWA);

        let first = vec![0.25f32; KV_CH];
        let replacement = vec![-0.5f32; KV_CH];
        cache.store(1, 0, &first);
        cache.store(1, SWA, &replacement);
        let vector = cache.vector(1, 0, SWA);
        let restored = cache.data[vector * HEAD_DIM] as f32 * cache.scales[vector];
        assert!((restored + 0.5).abs() < 0.01);
    }

    #[test]
    fn srht_is_orthonormal_and_invertible() {
        let mut a = [0.0f32; HEAD_DIM];
        let mut b = [0.0f32; HEAD_DIM];
        for i in 0..HEAD_DIM {
            a[i] = ((i * 17 + 3) % 29) as f32 / 7.0 - 2.0;
            b[i] = ((i * 11 + 5) % 31) as f32 / 9.0 - 1.5;
        }
        let original = a;
        let dot_before = dot(&a, &b);
        srht_forward(&mut a);
        srht_forward(&mut b);
        let dot_after = dot(&a, &b);
        assert!((dot_before - dot_after).abs() < 2e-4);
        srht_inverse(&mut a);
        for (got, want) in a.iter().zip(original) {
            assert!((got - want).abs() < 2e-5, "{got} vs {want}");
        }
    }

    #[test]
    fn q2_cache_only_grows_full_history_for_global_slots() {
        let mut pattern = [true; N_PHYS];
        pattern[0] = false;
        let context = 2048;
        let mut keys = Q2KvCache::new(context, &pattern, true);
        let mut values = Q2KvCache::new(context, &pattern, false);
        assert_eq!(keys.slot_caps[0], context);
        assert_eq!(keys.slot_caps[1], 0);
        assert_eq!(keys.recent.slot_caps[0], SWA);
        assert_eq!(keys.data.len(), N_KV * context * Q2_BYTES);
        assert_eq!(keys.scales.as_ref().unwrap().len(), N_KV * context);
        assert!(values.scales.is_none());

        let mut k = vec![0.0f32; KV_CH];
        let mut v = vec![0.0f32; KV_CH];
        for i in 0..KV_CH {
            k[i] = ((i * 13 + 1) % 37) as f32 / 11.0 - 1.5;
            v[i] = ((i * 7 + 2) % 31) as f32 / 8.0 - 1.875;
        }
        rms_heads(&mut v, N_KV, HEAD_DIM, EPS);
        keys.store(0, 0, &k, false);
        values.store(0, 0, &v, false);
        assert!(keys.data[..Q2_BYTES].iter().any(|&x| x != 0));
        assert!(values.data[..Q2_BYTES].iter().any(|&x| x != 0));

        // A sliding slot is ring-buffered in Q8 and consumes no Q2 history.
        let q2_before = keys.data.clone();
        keys.store(1, SWA, &k, true);
        assert_eq!(keys.data, q2_before);
        let vector = keys.recent.vector(1, 0, SWA);
        let restored = keys.recent.data[vector * HEAD_DIM] as f32 * keys.recent.scales[vector];
        assert!((restored - k[0]).abs() < 0.02);
    }
}
