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
use crate::quant::{GgmlType, dequantize_row};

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
    /// `[slot][time][channel]`. Time 0 is the oldest sample.
    conv: Vec<f32>,
    pos: usize,
    scratch: Scratch,
    logits: Vec<f32>,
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
        if !(1..=8192).contains(&context) {
            return Err("inkling context for this runner must be 1..=8192".into());
        }
        let vocab = model.vocab_rows;
        let kv = N_SLOT * context * N_KV * HEAD_DIM;
        Ok(Self {
            model,
            context,
            k_cache: vec![0.0; kv],
            v_cache: vec![0.0; kv],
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
        "profile calls {} q2 {:.1} ms q3 {:.1} ms q4 {:.1} ms q6 {:.1} ms other {:.1} ms",
        MATVEC_PROFILE.calls.load(Ordering::Relaxed),
        ms(MATVEC_PROFILE.q2.load(Ordering::Relaxed)),
        ms(MATVEC_PROFILE.q3.load(Ordering::Relaxed)),
        ms(MATVEC_PROFILE.q4.load(Ordering::Relaxed)),
        ms(MATVEC_PROFILE.q6.load(Ordering::Relaxed)),
        ms(MATVEC_PROFILE.other.load(Ordering::Relaxed)),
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
        // The per-query sink was subtracted from every real logit. A zero
        // extra logit is the sink key, and it contributes no value.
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
}
