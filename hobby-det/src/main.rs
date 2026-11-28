//! hobby-det CLI: prepare an integer artifact, generate from it, and prove the
//! determinism claims on the machine in front of you.

use anyhow::{bail, Context, Result};
use std::path::{Path, PathBuf};

use hobby_det::gemm::Kernel;
use hobby_det::model::{DetModel, KvCache};
use hobby_det::prepare::{prepare, PrepareOpts};
use hobby_det::sha256::HashChain;
use hobby_det::synth::{write_synth, SynthCfg};

const USAGE: &str = "\
hobby-det — deterministic integer-only inference for HobbyLM

USAGE:
  hobby-det prepare --gguf <model.gguf> --out <model.det> [options]
      --calib <file.txt>     calibration text (default: a small built-in sample)
      --calib-tokens <n>     tokens to calibrate on            [default 8192]
      --seq-len <n>          calibration sequence length       [default 512]
      --qk-alpha <a>         QK smoothing exponent             [default 0.3]
      --act-alpha <a>        activation smoothing exponent     [default 0.5]
      --no-smooth            disable all analytic smoothing (ablation)

  hobby-det gen --model <model.det> --gguf <model.gguf> --prompt <text> [options]
      -n <n>                 tokens to generate                [default 64]
      --chunk <n>            prefill chunk size                [default 512]
      --kernel <auto|scalar|simd>
      --threads <n>          rayon worker threads (0 = all cores)

  hobby-det demo --model <model.det> --gguf <model.gguf> [--prompt <text>] [-n <n>]
      Runs the same generation through deliberately different execution paths
      (thread counts, dot-product kernels, prefill chunkings) and chain-hashes
      the i32 logits of every step. All hashes must match.

  hobby-det verify [--model <model.det>]
      The same invariance checks on a synthetic model — no checkpoint needed.

  hobby-det ppl --model <model.det> --gguf <model.gguf> --text <file> [--float]
      Perplexity over non-overlapping segments (the standard protocol).
      --seqlen <n>           segment length                    [default 1024]
      --segments <n>         how many segments to score        [default all]

  hobby-det bench --task <hellaswag|lambada> --data <file.tsv> \\
                  --model <model.det> --gguf <model.gguf> [options]
      --limit <n>            items to score                    [default all]
      --kernel / --threads   as above; the score must not move
";

struct Args {
    cmd: String,
    map: std::collections::HashMap<String, String>,
    flags: std::collections::HashSet<String>,
}

impl Args {
    fn parse() -> Result<Args> {
        let mut it = std::env::args().skip(1);
        let cmd = it.next().unwrap_or_default();
        let mut map = std::collections::HashMap::new();
        let mut flags = std::collections::HashSet::new();
        let known_flags = ["--no-smooth", "--float", "--help", "-h"];
        let mut pending: Option<String> = None;
        for a in it {
            if let Some(k) = pending.take() {
                map.insert(k, a);
                continue;
            }
            if a.starts_with('-') {
                if known_flags.contains(&a.as_str()) {
                    flags.insert(a);
                } else {
                    pending = Some(a);
                }
            } else {
                bail!("unexpected positional argument `{a}`");
            }
        }
        if let Some(k) = pending {
            bail!("`{k}` needs a value");
        }
        Ok(Args { cmd, map, flags })
    }

    fn get(&self, k: &str) -> Option<&str> {
        self.map.get(k).map(|s| s.as_str())
    }
    fn req(&self, k: &str) -> Result<&str> {
        self.get(k).with_context(|| format!("missing required argument {k}"))
    }
    fn path(&self, k: &str) -> Result<PathBuf> {
        Ok(PathBuf::from(self.req(k)?))
    }
    fn num<T: std::str::FromStr>(&self, k: &str, default: T) -> Result<T> {
        match self.get(k) {
            None => Ok(default),
            Some(v) => v.parse::<T>().map_err(|_| anyhow::anyhow!("bad value for {k}: {v}")),
        }
    }
    fn has(&self, k: &str) -> bool {
        self.flags.contains(k)
    }
}

/// A short, varied English passage used when no calibration text is supplied.
/// Calibration only needs to see the *range* each channel reaches, but the
/// wider and more representative the text, the better the quantization grid
/// fits — point `--calib` at real data whenever you can.
const BUILTIN_CALIB: &str = "\
The city had grown around the river the way a hand closes around a coin, slowly and then \
all at once. Ships came up on the tide and left on it, and the men who worked the docks \
learned to read the water the way farmers read a sky. In the winter of that year the trade \
fell off, and for the first time in a generation the warehouses stood half empty.

Consider a function f defined on the closed interval from zero to one. If f is continuous, \
then it attains both a maximum and a minimum on that interval. The proof is short: the image \
of a compact set under a continuous map is compact, and a compact subset of the real line is \
closed and bounded, so it contains its supremum. This result fails without continuity, and it \
fails on an open interval, which is why both hypotheses appear in the statement.

def merge(left, right):
    out = []
    i = j = 0
    while i < len(left) and j < len(right):
        if left[i] <= right[j]:
            out.append(left[i]); i += 1
        else:
            out.append(right[j]); j += 1
    return out + left[i:] + right[j:]

Q: What is the capital of France? A: Paris. Q: Who wrote Pride and Prejudice? A: Jane Austen. \
Q: What is the boiling point of water at sea level? A: One hundred degrees Celsius.

Between 1750 and 1850 the population of England roughly tripled, while the share of workers \
employed in agriculture fell by half. Historians still argue about how much of this was caused \
by new machinery and how much by cheaper food, better roads, and a legal system that made it \
easy to form companies. What is not in dispute is that living standards for most people \
improved very little until the second half of the period.

She said it was fine. It was not fine, and both of them knew it, but there are conversations \
that only work if you agree not to have them. He put the kettle on instead, and outside the \
window a bus went past with its lights on in the middle of the afternoon.

The mitochondrion generates most of the cell's supply of adenosine triphosphate, which is used \
as a source of chemical energy. It has its own small genome, a circular molecule of DNA that \
resembles a bacterial chromosome more than it does the chromosomes in the nucleus. This is the \
principal evidence for the endosymbiotic theory: mitochondria were once free-living bacteria \
that were engulfed by an ancestral cell and never left.
";

fn tokenize(gguf: &Path, text: &str) -> Result<(hobby_rs::Tokenizer, Vec<u32>)> {
    let g = hobby_rs::gguf::Gguf::open(gguf)?;
    let tok = hobby_rs::Tokenizer::from_gguf(&g)?;
    let ids = tok.encode(text);
    Ok((tok, ids))
}

fn set_threads(n: usize) {
    if n > 0 {
        let _ = rayon::ThreadPoolBuilder::new().num_threads(n).build_global();
    }
}

fn main() -> Result<()> {
    let args = match Args::parse() {
        Ok(a) => a,
        Err(e) => {
            eprintln!("{USAGE}\nerror: {e}");
            std::process::exit(2);
        }
    };
    if args.has("--help") || args.has("-h") || args.cmd.is_empty() {
        println!("{USAGE}");
        return Ok(());
    }
    match args.cmd.as_str() {
        "prepare" => cmd_prepare(&args),
        "gen" => cmd_gen(&args),
        "demo" => cmd_demo(&args),
        "verify" => cmd_verify(&args),
        "ppl" => cmd_ppl(&args),
        "bench" => cmd_bench(&args),
        other => {
            eprintln!("{USAGE}\nerror: unknown command `{other}`");
            std::process::exit(2);
        }
    }
}

fn cmd_prepare(args: &Args) -> Result<()> {
    let gguf = args.path("--gguf")?;
    let out = args.path("--out")?;
    let mut opts = PrepareOpts {
        calib_tokens: args.num("--calib-tokens", 8192usize)?,
        seq_len: args.num("--seq-len", 512usize)?,
        qk_alpha: args.num("--qk-alpha", 0.3f64)?,
        act_alpha: args.num("--act-alpha", 0.5f64)?,
        smooth: !args.has("--no-smooth"),
        ..PrepareOpts::default()
    };
    let text = match args.get("--calib") {
        Some(p) => std::fs::read_to_string(p).with_context(|| format!("read {p}"))?,
        None => {
            eprintln!(
                "note: no --calib given, using the small built-in sample. \
                 Point --calib at real text for a better-fitted artifact."
            );
            BUILTIN_CALIB.to_string()
        }
    };
    let (_, mut ids) = tokenize(&gguf, &text)?;
    if ids.len() > opts.calib_tokens {
        ids.truncate(opts.calib_tokens);
    }
    if ids.len() < opts.seq_len {
        opts.seq_len = ids.len().max(2);
    }
    let t0 = std::time::Instant::now();
    prepare(&gguf, &out, &ids, &opts)?;
    eprintln!("prepare took {:.1}s", t0.elapsed().as_secs_f64());
    Ok(())
}

fn load_model(args: &Args) -> Result<DetModel> {
    let path = args.path("--model")?;
    let kern = Kernel::parse(args.get("--kernel").unwrap_or("auto"))
        .context("--kernel must be auto, scalar or simd")?;
    DetModel::load(&path, kern)
}

fn cmd_gen(args: &Args) -> Result<()> {
    set_threads(args.num("--threads", 0usize)?);
    let gguf = args.path("--gguf")?;
    let m = load_model(args)?;
    let prompt = args.get("--prompt").unwrap_or("The capital of France is");
    let (tok, ids) = tokenize(&gguf, prompt)?;
    if ids.is_empty() {
        bail!("empty prompt");
    }
    let n: usize = args.num("-n", 64usize)?;
    let chunk: usize = args.num("--chunk", 512usize)?;
    eprintln!(
        "kernel={} threads={} weights={:.1} MiB",
        m.kernel.name(),
        rayon::current_num_threads(),
        m.weight_bytes() as f64 / (1024.0 * 1024.0)
    );
    let t0 = std::time::Instant::now();
    let mut cache = KvCache::new(&m.cfg);
    let (out, _) = m.generate(&ids, n, chunk, &mut cache);
    let dt = t0.elapsed().as_secs_f64();
    println!("{}{}", prompt, tok.decode(&out));
    eprintln!("\n{} tokens in {:.1}s ({:.2} tok/s)", n, dt, n as f64 / dt);
    Ok(())
}

/// Generate and chain-hash the i32 logits of every step.
fn run_chain(m: &DetModel, ids: &[u32], n: usize, chunk: usize) -> (HashChain, HashChain, Vec<u32>) {
    let mut cache = KvCache::new(&m.cfg);
    let (toks, steps) = m.generate(ids, n, chunk, &mut cache);
    let mut lc = HashChain::new("hobby-det-logits-v1");
    let mut tc = HashChain::new("hobby-det-tokens-v1");
    for (t, l) in toks.iter().zip(steps.iter()) {
        // the dyadic scale is part of the answer, not just the mantissas
        let mut bytes: Vec<u8> = l.row.m.to_le_bytes().to_vec();
        bytes.extend_from_slice(&l.row.k.to_le_bytes());
        bytes.extend(l.data.iter().flat_map(|v| v.to_le_bytes()));
        lc.update(&bytes);
        tc.update(&t.to_le_bytes());
    }
    (lc, tc, toks)
}

fn cmd_demo(args: &Args) -> Result<()> {
    let gguf = args.path("--gguf")?;
    let path = args.path("--model")?;
    let prompt = args
        .get("--prompt")
        .unwrap_or("The capital of France is a city that");
    let n: usize = args.num("-n", 48usize)?;
    let (tok, ids) = tokenize(&gguf, prompt)?;

    let base = DetModel::load(&path, Kernel::Auto)?.with_sha(&path)?;
    println!("artifact sha256: {}…", &base.artifact_sha[..16]);
    println!(
        "  (runs on different machines are only comparable when this matches)\n\
         hardware: {} cores, avx2={}, {} tokens generated per row\n",
        num_cpus(),
        hobby_det::gemm::simd_available(),
        n
    );

    // Every row below computes the same thing along a deliberately different
    // execution path. Anything that changes a reduction order, a work split or
    // a kernel is fair game.
    struct Cfg {
        label: &'static str,
        threads: usize,
        kernel: Kernel,
        chunk: usize,
    }
    let cfgs = [
        Cfg { label: "all cores, simd, one-shot prefill", threads: 0, kernel: Kernel::Auto, chunk: 4096 },
        Cfg { label: "1 thread,   simd, one-shot prefill", threads: 1, kernel: Kernel::Auto, chunk: 4096 },
        Cfg { label: "all cores, SCALAR kernel", threads: 0, kernel: Kernel::Scalar, chunk: 4096 },
        Cfg { label: "1 thread,   SCALAR kernel", threads: 1, kernel: Kernel::Scalar, chunk: 4096 },
        Cfg { label: "all cores, prefill in chunks of 7", threads: 0, kernel: Kernel::Auto, chunk: 7 },
        Cfg { label: "all cores, prefill token-by-token", threads: 0, kernel: Kernel::Auto, chunk: 1 },
    ];

    println!("{:<38} {:>14} {:>14}   {}", "configuration", "logits hash", "tokens hash", "time");
    let scalar_model = DetModel::load(&path, Kernel::Scalar)?;
    let mut hashes: Vec<(String, String, String)> = Vec::new();
    for c in &cfgs {
        let m = if c.kernel == Kernel::Scalar { &scalar_model } else { &base };
        let t0 = std::time::Instant::now();
        let (lc, tc, _) = if c.threads == 0 {
            run_chain(m, &ids, n, c.chunk)
        } else {
            let pool = rayon::ThreadPoolBuilder::new().num_threads(c.threads).build()?;
            pool.install(|| run_chain(m, &ids, n, c.chunk))
        };
        println!(
            "{:<38} {:>14} {:>14}   {:.1}s",
            c.label,
            lc.hex12(),
            tc.hex12(),
            t0.elapsed().as_secs_f64()
        );
        hashes.push((c.label.to_string(), lc.hex12(), tc.hex12()));
    }
    let uniq: std::collections::BTreeSet<&String> = hashes.iter().map(|h| &h.1).collect();
    println!();
    if uniq.len() == 1 {
        println!(
            "{} configurations, {} unique logits hash — bit-identical throughout.",
            hashes.len(),
            uniq.len()
        );
    } else {
        println!(
            "DIVERGENCE: {} unique logits hashes across {} configurations — this is a bug.",
            uniq.len(),
            hashes.len()
        );
    }

    // ---- the float contrast, on the part of an MoE that has a cliff ----
    let probe_n: usize = args.num("--probe-tokens", 128usize)?;
    if probe_n > 0 {
        println!("\n--- float routing under a changed summation order ---");
        // probed on ordinary prose rather than the demo prompt: routing
        // exposure is a property of the traffic, not of one sentence
        let (_, probe_ids) = tokenize(&gguf, BUILTIN_CALIB)?;
        router_experiment(&gguf, &probe_ids, probe_n)?;
    }

    let mut cache = KvCache::new(&base.cfg);
    let (out, _) = base.generate(&ids, n.min(32), 4096, &mut cache);
    println!("\nsample: {}{}", prompt, tok.decode(&out));
    if uniq.len() != 1 {
        std::process::exit(1);
    }
    Ok(())
}

fn num_cpus() -> usize {
    std::thread::available_parallelism().map(|v| v.get()).unwrap_or(1)
}

/// Measure what float nondeterminism costs in a Mixture-of-Experts.
///
/// The router's job is a *discrete* one: score the experts, keep the top k.
/// The scores come out of a dot product, and a dot product's value in floating
/// point depends on the order it is summed in — set by the kernel, the vector
/// width, the thread split and the library version, none of which are part of
/// the model. This runs the real float forward and, at every MoE layer of every
/// token, re-scores the router three ways that differ only in summation order.
fn router_experiment(gguf: &Path, ids: &[u32], budget: usize) -> Result<()> {
    let n = ids.len().min(budget);
    let opts = PrepareOpts {
        seq_len: n.max(2),
        verbose: false,
        ..PrepareOpts::default()
    };
    let p = hobby_det::prepare::probe_router(gguf, &ids[..n], &opts)?;
    if p.decisions == 0 {
        println!("  (no MoE layers to probe)");
        return Ok(());
    }
    let mut gaps = p.gaps.clone();
    gaps.sort_by(|a, b| a.partial_cmp(b).unwrap());
    println!(
        "  {} routing decisions (real activations, every MoE layer x {n} tokens), summed 3 ways",
        p.decisions
    );
    println!(
        "  summation-order noise in the scores: up to {:.2e}",
        p.max_noise
    );
    println!(
        "  margin at the top-k cut: min {:.2e}, p1 {:.2e}, median {:.2e}",
        p.min_gap,
        gaps[gaps.len() / 100],
        gaps[gaps.len() / 2]
    );
    println!(
        "  decisions whose margin was inside that noise: {} ({:.3}%)",
        p.at_risk,
        100.0 * p.at_risk as f64 / p.decisions as f64
    );
    println!(
        "  expert set actually changed: {} ({:.3}%)",
        p.flips,
        100.0 * p.flips as f64 / p.decisions as f64
    );
    if p.flips == 0 {
        println!(
            "  A flip is rare per decision — but it is not a rounding difference when it\n  \
             happens, it is a different feed-forward network, and a served model makes\n  \
             {} of these decisions per token. The integer router makes the same choice in\n  \
             every summation order by construction: the score is an exact integer, so a tie\n  \
             is a fact rather than an artifact, and the tie-break is a stated rule.",
            p.decisions / n.max(1)
        );
    } else {
        println!(
            "  Each of those {} is not a rounding difference — it is a token routed through a\n  \
             different feed-forward network. The integer router cannot do this: the score is\n  \
             an exact integer and the tie-break is a stated rule (lowest expert id).",
            p.flips
        );
    }
    Ok(())
}

fn cmd_verify(args: &Args) -> Result<()> {
    let path = match args.get("--model") {
        Some(p) => PathBuf::from(p),
        None => {
            let p = std::env::temp_dir().join("hobby-det-verify.det");
            eprintln!("no --model given; building a synthetic artifact at {}", p.display());
            write_synth(&p, &SynthCfg::default(), 0xC0FFEE)?;
            p
        }
    };
    let m = DetModel::load(&path, Kernel::Auto)?;
    let prompt: Vec<u32> = (0..17).map(|i| ((i * 37 + 5) % m.cfg.vocab) as u32).collect();
    let n = 12;

    let base = run_chain(&m, &prompt, n, 4096).0.hex12();
    let mut ok = true;
    let mut check = |name: &str, got: String| {
        let pass = got == base;
        ok &= pass;
        println!("  {:<44} {}  {}", name, got, if pass { "ok" } else { "DIFFERS" });
    };
    check("repeat run".into(), run_chain(&m, &prompt, n, 4096).0.hex12());
    check("prefill in chunks of 3", run_chain(&m, &prompt, n, 3).0.hex12());
    check("prefill token-by-token", run_chain(&m, &prompt, n, 1).0.hex12());
    let ms = DetModel::load(&path, Kernel::Scalar)?;
    check("scalar kernel", run_chain(&ms, &prompt, n, 4096).0.hex12());
    for t in [1usize, 2, 4] {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(t).build()?;
        check(
            &format!("{t} rayon thread(s)"),
            pool.install(|| run_chain(&m, &prompt, n, 4096)).0.hex12(),
        );
    }
    println!("\n{}", if ok { "all invariances hold" } else { "FAILED" });
    if !ok {
        std::process::exit(1);
    }
    Ok(())
}

fn cmd_ppl(args: &Args) -> Result<()> {
    set_threads(args.num("--threads", 0usize)?);
    let gguf = args.path("--gguf")?;
    let text = std::fs::read_to_string(args.req("--text")?)?;
    let (_, ids) = tokenize(&gguf, &text)?;
    let seqlen: usize = args.num("--seqlen", 1024usize)?;
    let segments: usize = args.num("--segments", usize::MAX)?;
    if ids.len() < 2 {
        bail!("need at least 2 tokens of evaluation text");
    }
    let m = load_model(args)?;
    let n_seg = ids.len().div_ceil(seqlen).min(segments);
    println!(
        "{} tokens, {} non-overlapping segments of {}",
        ids.len().min(n_seg * seqlen),
        n_seg,
        seqlen
    );

    let t0 = std::time::Instant::now();
    let (ppl, nll, count, hash) = hobby_det::bench::perplexity(&m, &ids, seqlen, segments);
    println!(
        "int8  ppl {:.4}   nll {:.10}   over {count} predictions   i32-logits hash {hash}   [{:.0}s]",
        ppl,
        nll,
        t0.elapsed().as_secs_f64()
    );

    if args.has("--float") {
        // The float engine has no batched per-position logit path, so this runs
        // token-at-a-time and is slow; keep --segments small when using it.
        let g = hobby_rs::gguf::Gguf::open(&gguf)?;
        let cfg = hobby_rs::Config::from_gguf(&g)?;
        let fm = hobby_rs::model::Model::load(&g, cfg.clone(), false)?;
        let mut fnll = 0f64;
        let mut fcount = 0usize;
        let t0 = std::time::Instant::now();
        for seg in ids.chunks(seqlen).take(segments) {
            if seg.len() < 2 {
                continue;
            }
            let mut fcache = hobby_rs::model::KvCache::new(&cfg);
            for (t, &tid) in seg.iter().enumerate().take(seg.len() - 1) {
                let lg = fm.forward(tid, t, &mut fcache);
                fnll += neg_log_prob(&lg, seg[t + 1] as usize);
                fcount += 1;
            }
        }
        let fmean = fnll / fcount.max(1) as f64;
        println!(
            "f32   ppl {:.4}   nll {:.10}   over {fcount} predictions   [{:.0}s]",
            fmean.exp(),
            fmean,
            t0.elapsed().as_secs_f64()
        );
        println!("ratio {:.6}", ppl / fmean.exp());
    }
    Ok(())
}

fn cmd_bench(args: &Args) -> Result<()> {
    set_threads(args.num("--threads", 0usize)?);
    let gguf = args.path("--gguf")?;
    let task = args.req("--task")?.to_string();
    let data = std::fs::read_to_string(args.req("--data")?)?;
    let limit: usize = args.num("--limit", usize::MAX)?;
    let m = load_model(args)?;
    let g = hobby_rs::gguf::Gguf::open(&gguf)?;
    let tok = hobby_rs::Tokenizer::from_gguf(&g)?;

    let t0 = std::time::Instant::now();
    let r = match task.as_str() {
        "hellaswag" => hobby_det::bench::hellaswag(&m, &tok, &data, limit)?,
        "lambada" => hobby_det::bench::lambada(&m, &tok, &data, limit)?,
        other => bail!("unknown --task `{other}` (hellaswag | lambada)"),
    };
    let extra = if r.extra.is_empty() { String::new() } else { format!("  {}", r.extra) };
    println!(
        "{task} n={} acc {:.4} acc_norm {:.4}{extra}  decisions {}  [{:.1}s, kernel={}, threads={}]",
        r.n,
        r.acc,
        r.acc_norm,
        r.decisions,
        t0.elapsed().as_secs_f64(),
        m.kernel.name(),
        rayon::current_num_threads()
    );
    Ok(())
}

/// Cross-entropy of one position. FLOAT — this is analysis of the integer
/// logits, not part of the model.
fn neg_log_prob(logits: &[f32], target: usize) -> f64 {
    let valid = hobby_rs::GPT2_VALID.min(logits.len());
    let lg = &logits[..valid];
    let mx = lg.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
    let sum: f64 = lg.iter().map(|&v| (v as f64 - mx).exp()).sum();
    mx + sum.ln() - logits[target] as f64
}
