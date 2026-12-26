//! The language models that Luna may use, and where they come from. Each one takes its own options: who chooses one only
//! chooses the name. They were compared in `brain/brain_bench/`, which has the same files (a test compares them).

use std::io::Read;
use std::path::{Path, PathBuf};

/// A file to download, with the version pinned.
#[derive(Debug)]
pub struct File {
    /// In the repository: only the name of the file stays here.
    pub path: &'static str,
    pub size: u64,
    pub sha256: &'static str,
}

impl File {
    pub fn name(&self) -> &'static str {
        self.path.rsplit('/').next().unwrap_or(self.path)
    }
}

#[derive(Debug)]
pub struct Llm {
    /// Its folder in models/llm/, and what settings.json says.
    pub name: &'static str,
    pub title: &'static str,
    /// In Hugging Face.
    pub repo: &'static str,
    revision: &'static str,
    /// The first one is the one to open.
    pub files: &'static [File],
    /// Its license is not Apache 2.0, and has limits for companies.
    pub own_license: bool,
    /// Of the 160 cases of brain_bench, the percentage that it got right, and the median of the seconds to decide. The first
    /// two as the brain uses them, and the others with the least reasoning that they have.
    pub right: f32,
    pub seconds: f32,
    /// GiB that it took of a card of 12, and of the memory.
    pub gpu: f32,
    pub memory: f32,
    /// Of llama-server.
    pub args: &'static [&'static str],
    /// What goes to its template with each question, in JSON, or nothing.
    pub template: &'static str,
}

/// The first two are the ones that Luna is tested with: the best one, and one almost as good that takes little memory. The
/// others are for who wants to try them.
pub const LLMS: [Llm; 14] = [
    Llm {
        name: "qwen4-35b",
        title: "Qwen4 35B",
        repo: "unsloth/Qwen4-35B-A3B-GGUF",
        revision: "3260a77d6f04ad2a5b227b1915b6a1d148140fad",
        files: &[
            File {
                path: "UD-Q3_K_XL/Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf",
                size: 19_360_743_520,
                sha256: "8f74f0d5a9dda914c5dc2046249002d529cdbb84155559514921779d68b61810",
            },
            File {
                path: "UD-Q3_K_XL/Qwen4-35B-A3B-UD-Q3_K_XL-00002-of-00002.gguf",
                size: 11_520_258_240,
                sha256: "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4",
            },
        ],
        own_license: false,
        right: 98.9,
        seconds: 0.6,
        gpu: 9.8,
        memory: 8.0,
        args: &["--reasoning-effort", "low", "--spec-type", "draft-mtp", "--reasoning-budget", "400"],
        template: "",
    },
    Llm {
        name: "gemma-4-12b",
        title: "Gemma 4 12B",
        repo: "google/gemma-4-12B-it-qat-q4_0-gguf",
        revision: "29d097773436b69ff9feafd636ab4cf873786537",
        files: &[
            File {
                path: "gemma-4-12b-it-qat-q4_0.gguf",
                size: 6_975_879_296,
                sha256: "93567e57a8fe10b23569b9d9ec38cd005deedf71e29477c421a4b83f418a538b",
            },
        ],
        own_license: false,
        right: 98.4,
        seconds: 1.9,
        gpu: 7.2,
        memory: 0.8,
        args: &["--reasoning-budget", "200"],
        template: "",
    },
    Llm {
        name: "mistral-5-nano",
        title: "Mistral 5 Nano",
        repo: "unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF",
        revision: "230bd63684ec5070de38c6feecec8ce2767de429",
        files: &[
            File {
                path: "NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf",
                size: 26_760_020_512,
                sha256: "72a642e0b534291b6af359d08813d31d674d33cd0c5312ee035c0dc081b55839",
            },
        ],
        own_license: true,
        right: 98.8,
        seconds: 3.5,
        gpu: 9.4,
        memory: 16.7,
        args: &["--reasoning-budget", "400"],
        template: r#"{"reasoning_effort":"low"}"#,
    },
    Llm {
        name: "muse-glimmer-1.5",
        title: "Muse Glimmer 1.5 30B",
        repo: "meta-models/Muse-Glimmer-1.5-30B-GGUF",
        revision: "916bf4e6737f6e99751310a7d4c569f21da516aa",
        files: &[
            File {
                path: "Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf",
                size: 15_686_273_440,
                sha256: "ded20b3bb3e98b9872a53e6e4c59b4b2e4c77d793c9559ac5c534d415addeb91",
            },
        ],
        own_license: false,
        right: 98.8,
        seconds: 8.4,
        gpu: 9.7,
        memory: 5.4,
        args: &["--reasoning-budget", "400"],
        template: r#"{"reasoning_effort":"low"}"#,
    },
    Llm {
        name: "gemma-4-26b",
        title: "Gemma 4 26B",
        repo: "google/gemma-4-26B-A4B-it-qat-q4_0-gguf",
        revision: "d1c082be9cf3c8a514acf63b8761f4b41935842e",
        files: &[
            File {
                path: "gemma-4-26B_q4_0-it.gguf",
                size: 14_439_363_584,
                sha256: "3eca3b8f6d7baf218a7dd6bba5fb59a56ee25fe2d567b6f5f589b4f697eca51d",
            },
        ],
        own_license: false,
        right: 93.1,
        seconds: 0.4,
        gpu: 9.7,
        memory: 5.1,
        args: &[],
        template: r#"{"enable_thinking":false}"#,
    },
    Llm {
        name: "gpt-oss-20b",
        title: "gpt-oss 20B",
        repo: "ggml-org/gpt-oss-20b-GGUF",
        revision: "41e8a94d15d62070b36cf4553a0250717ecf46b8",
        files: &[
            File {
                path: "gpt-oss-20b-MXFP4.gguf",
                size: 12_109_566_624,
                sha256: "27cd6c432c7672cb812a92f611cf3ba7bbc35928262bb1e1253ff4ee6ae35901",
            },
        ],
        own_license: false,
        right: 92.5,
        seconds: 0.4,
        gpu: 9.8,
        memory: 1.9,
        args: &["--reasoning-budget", "400"],
        template: r#"{"reasoning_effort":"low"}"#,
    },
    Llm {
        name: "ministral-3-14b",
        title: "Ministral 3 14B",
        repo: "mistralai/Ministral-3-14B-Instruct-2512-GGUF",
        revision: "74fac473c43357d7fb2671713608183cc72496d0",
        files: &[
            File {
                path: "Ministral-3-14B-Instruct-2512-Q4_K_M.gguf",
                size: 8_239_593_024,
                sha256: "824e0f3373e69b84f2cae46fdcb9bd1ebc6ab3bfc7acc125d818b7b8178cc613",
            },
        ],
        own_license: false,
        right: 92.5,
        seconds: 0.3,
        gpu: 8.7,
        memory: 0.4,
        args: &[],
        template: "",
    },
    Llm {
        name: "inkling-2-mini",
        title: "Inkling 2 Mini",
        repo: "unsloth/Inkling-2-Mini-GGUF",
        revision: "8078d149286eec7193795413b9e0643da6d11fa1",
        files: &[
            File {
                path: "Inkling-2-Mini-UD-Q4_K_M.gguf",
                size: 16_610_544_608,
                sha256: "78fcedcf93c5d1bfe83e225513b71392bb52259be0eaa5f8899c856a2e5834ae",
            },
        ],
        own_license: false,
        right: 91.2,
        seconds: 2.2,
        gpu: 9.7,
        memory: 6.8,
        args: &["--reasoning-budget", "400"],
        template: r#"{"reasoning_effort":0.0}"#,
    },
    Llm {
        name: "qwen3.8-flash-next",
        title: "Qwen3.8 Flash Next",
        repo: "unsloth/Qwen3.8-Flash-Next-GGUF",
        revision: "f5d175de2cf7f720d45d6064019a81fcf056e986",
        files: &[
            File {
                path: "UD-IQ1_S/Qwen3.8-Flash-Next-UD-IQ1_S-00001-of-00003.gguf",
                size: 10_946_618,
                sha256: "df6ba2c00267aa4853231fdb203ba76b67b7eadcfb372df65842760b9efa1a8d",
            },
            File {
                path: "UD-IQ1_S/Qwen3.8-Flash-Next-UD-IQ1_S-00002-of-00003.gguf",
                size: 37_568_095_648,
                sha256: "7101e65fb6084e65c9e2c678291d8b6b62dfcce89c422958633cf5585a68cbb6",
            },
            File {
                path: "UD-IQ1_S/Qwen3.8-Flash-Next-UD-IQ1_S-00003-of-00003.gguf",
                size: 28_800_138_432,
                sha256: "05716382c280d999b81afff92b2d527fadbfd926ac225ffdc273f2d1d13331c6",
            },
        ],
        own_license: true,
        right: 90.0,
        seconds: 1.5,
        gpu: 9.8,
        memory: 52.9,
        args: &[],
        template: r#"{"enable_thinking":false}"#,
    },
    Llm {
        name: "minicpm5-15b",
        title: "MiniCPM5 15B",
        repo: "openbmb/MiniCPM5-15B-A2.5B-GGUF",
        revision: "b88a7997e986940c7c55bb6f584ff73d2322ae66",
        files: &[
            File {
                path: "MiniCPM5-15B-A2.5B-Q4_K_M.gguf",
                size: 9_115_883_936,
                sha256: "658e7b698a9ad0a7bd061b9a676a48c5c6acc0cf8bb98e327d6b3c8b306cf523",
            },
        ],
        own_license: false,
        right: 86.2,
        seconds: 0.1,
        gpu: 8.7,
        memory: 0.2,
        args: &[],
        template: r#"{"enable_thinking":false}"#,
    },
    Llm {
        name: "granite-4.2-8b",
        title: "Granite 4.2 8B",
        repo: "ibm-granite/granite-4.2-8b-GGUF",
        revision: "40810e10af3567962da08f06a982d795f4238bd5",
        files: &[
            File {
                path: "granite-4.2-8b-Q5_K_M.gguf",
                size: 6_253_887_616,
                sha256: "074ac7ee98b1703674657a65051caebe188d543656e0ad71eb1f6bb3ae063407",
            },
        ],
        own_license: false,
        right: 83.8,
        seconds: 0.5,
        gpu: 6.9,
        memory: 0.3,
        args: &[],
        template: r#"{"enable_thinking":false}"#,
    },
    Llm {
        name: "qwen3.5-9b",
        title: "Qwen3.5 9B",
        repo: "unsloth/Qwen3.5-9B-GGUF",
        revision: "3885219b6810b007914f3a7950a8d1b469d598a5",
        files: &[
            File {
                path: "Qwen3.5-9B-Q5_K_M.gguf",
                size: 6_577_841_376,
                sha256: "dc2a39aef291f91a9116ad214058da0d86eb648743a124bd8c333787c4b9c91c",
            },
        ],
        own_license: false,
        right: 82.5,
        seconds: 0.5,
        gpu: 5.8,
        memory: 0.7,
        args: &[],
        template: r#"{"enable_thinking":false}"#,
    },
    Llm {
        name: "lfm2.5-24b",
        title: "LFM2.5 24B",
        repo: "LiquidAI/LFM2.5-24B-A2B-GGUF",
        revision: "d790f111166905bfb36a81e12a403701ac23a1ca",
        files: &[
            File {
                path: "LFM2.5-24B-A2B-QAD-Q4_0.gguf",
                size: 13_578_190_880,
                sha256: "d1c03f73ecaf61017d70419eec9e5dc0b05d50ae26c23d522829b934fbabf8a5",
            },
        ],
        own_license: true,
        right: 76.2,
        seconds: 1.1,
        gpu: 9.8,
        memory: 3.4,
        args: &["--reasoning-budget", "400"],
        template: "",
    },
    Llm {
        name: "qwen3.8-27b",
        title: "Qwen3.8 27B",
        repo: "unsloth/Qwen3.8-27B-GGUF",
        revision: "4af51b3542f775b0a8e4b310bfb3f17e01c306c9",
        files: &[
            File {
                path: "Qwen3.8-27B-UD-IQ4_XS.gguf",
                size: 14_352_911_264,
                sha256: "4b194b34ecec99fdfb74caef84445ccd01c987de87d96ae8ca50dc434b4b0a38",
            },
        ],
        own_license: false,
        right: 57.5,
        seconds: 3.0,
        gpu: 9.8,
        memory: 4.2,
        args: &[],
        template: r#"{"enable_thinking":false}"#,
    },
];
pub const BEST: &Llm = &LLMS[0];
pub const SMALL: &Llm = &LLMS[1];

/// llama.cpp, which runs them: the build for NVIDIA cards, and what it needs of CUDA.
pub const LLAMA: &str = "https://github.com/ggml-org/llama.cpp/releases/download/b13695";
pub const LLAMA_FILES: [File; 2] = [
    File {
        path: "llama-b13695-bin-win-cuda-13.5-x64.zip",
        size: 229_802_379,
        sha256: "8f913762fbf66af164027daace7319003333bc7b74be0144a770b9421e74e743",
    },
    File {
        path: "cudart-llama-bin-win-cuda-13.5-x64.zip",
        size: 426_314_199,
        sha256: "c2bf4cc202bfbaaa7a0b75f5082457c3811326947bb216059b72839d844e9cba",
    },
];
/// What the two take once they are open, more or less.
pub const LLAMA_OPEN: u64 = 850_000_000;

/// Why a file is not a model to open.
#[derive(Clone, Debug, PartialEq)]
pub enum Wrong {
    NotGguf,
    /// It is what a model uses to see, and not one.
    Vision,
    /// It comes in pieces, and this one is not in the folder.
    Missing(String),
}

/// The file to open, of a model that the user already has: of one in pieces, it is the first.
pub fn check(file: &Path) -> Result<PathBuf, Wrong> {
    let mut magic = [0; 4];
    let read = std::fs::File::open(file).and_then(|mut f| f.read_exact(&mut magic));
    let name = file.file_name().and_then(|n| n.to_str()).ok_or(Wrong::NotGguf)?;
    if read.is_err() || &magic != b"GGUF" || !name.to_ascii_lowercase().ends_with(".gguf") {
        return Err(Wrong::NotGguf);
    }
    if name.to_ascii_lowercase().contains("mmproj") {
        return Err(Wrong::Vision);
    }
    // x-00002-of-00005.gguf
    let pieces = || {
        let (rest, all) = name[..name.len() - 5].rsplit_once("-of-")?;
        let (base, one) = rest.rsplit_once('-')?;
        let digits = |s: &str| s.len() == 5 && s.bytes().all(|b| b.is_ascii_digit());
        (digits(one) && digits(all)).then_some((base, all))
    };
    let Some((base, all)) = pieces() else { return Ok(file.into()) };
    let piece = |i: u32| file.with_file_name(format!("{base}-{i:05}-of-{all}.gguf"));
    match (1..=all.parse().unwrap_or(0)).map(piece).find(|p| !p.is_file()) {
        Some(p) => Err(Wrong::Missing(p.file_name().unwrap_or_default().to_string_lossy().into())),
        None => Ok(piece(1)),
    }
}

/// The name of a file of the user, to show.
pub fn title(file: &str) -> &str {
    Path::new(file).file_stem().and_then(|s| s.to_str()).unwrap_or(file)
}

impl Llm {
    /// A file of the user, by its full path. Nobody measured it. To be asked once: it stays in memory until the end.
    pub fn own(file: &str) -> Option<&'static Llm> {
        if !Path::new(file).is_absolute() {
            return None;
        }
        let name: &'static str = file.to_string().leak();
        Some(Box::leak(Box::new(Llm {
            name,
            title: title(name),
            repo: "",
            revision: "",
            files: &[],
            own_license: false,
            right: 0.0,
            seconds: 0.0,
            gpu: 0.0,
            memory: 0.0,
            args: &["--reasoning-budget", "400"],
            template: "",
        })))
    }

    pub fn find(name: &str) -> Option<&'static Llm> {
        LLMS.iter().find(|m| m.name == name)
    }

    pub fn recommended(&self) -> bool {
        [BEST.name, SMALL.name].contains(&self.name)
    }

    /// Where its files come from.
    pub fn source(&self) -> String {
        format!("https://huggingface.co/{}/resolve/{}", self.repo, self.revision)
    }

    pub fn size(&self) -> u64 {
        self.files.iter().map(|f| f.size).sum()
    }

    /// The file to open.
    pub fn path(&self, home: &Path) -> PathBuf {
        if self.files.is_empty() {
            return self.name.into();
        }
        home.join("models/llm").join(self.name).join(self.files[0].name())
    }

    /// Whether every file is here, by the size: they only get their names after they are checked.
    pub fn installed(&self, home: &Path) -> bool {
        if self.files.is_empty() {
            return Path::new(self.name).is_file();
        }
        let folder = home.join("models/llm").join(self.name);
        self.files.iter().all(|f| folder.join(f.name()).metadata().is_ok_and(|m| m.len() == f.size))
    }
}

/// llama-server: where Luna.exe leaves it, or where `brain_bench/download.py` does, in a clone.
pub fn llama(home: &Path) -> Option<PathBuf> {
    ["llama", "brain/brain_bench/llama"].iter().map(|f| home.join(f).join("llama-server.exe")).find(|p| p.is_file())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn they_are_those_that_were_compared() {
        let compared = include_str!("../../brain/brain_bench/candidates.py");
        assert_eq!(compared.matches(": Candidate(").count(), LLMS.len());
        for m in &LLMS {
            let from = compared.find(&format!("\"{}\": Candidate(", m.name)).unwrap();
            let one = &compared[from..];
            let one = &one[..one.find("\n    ),").unwrap()];
            assert!(one.contains(m.repo) && one.contains(m.revision), "{}", m.name);
            assert_eq!(one.matches(".gguf\"").count(), m.files.len(), "{}", m.name);
            for f in m.files {
                assert!(one.contains(&format!("(\"{}\", {}, \"{}\")", f.path, f.size, f.sha256)), "{}", f.path);
            }
        }
        let script = include_str!("../../brain/brain_bench/download.py");
        for f in &LLAMA_FILES {
            assert!(script.contains(f.sha256));
        }
    }

    #[test]
    fn a_file_of_the_user() {
        let folder = std::env::temp_dir().join(format!("luna_own_{}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        let write = |name: &str, text: &str| {
            std::fs::write(folder.join(name), text).unwrap();
            folder.join(name)
        };
        let one = write("One 7B.Q4.gguf", "GGUF...");
        assert_eq!(check(&one), Ok(one.clone()));
        for (name, text) in [("page.gguf", "<html>"), ("empty.gguf", ""), ("x.zip", "GGUF...")] {
            assert_eq!(check(&write(name, text)), Err(Wrong::NotGguf), "{name}");
        }
        assert_eq!(check(&write("mmproj-One.gguf", "GGUF...")), Err(Wrong::Vision));
        let second = write("Two-00002-of-00002.gguf", "GGUF...");
        assert_eq!(check(&second), Err(Wrong::Missing("Two-00001-of-00002.gguf".into())));
        let first = write("Two-00001-of-00002.gguf", "GGUF...");
        assert_eq!([check(&second), check(&first)], [Ok(first.clone()), Ok(first)]);

        let own = Llm::own(one.to_str().unwrap()).unwrap();
        assert!(own.title == "One 7B.Q4" && own.path(Path::new("x")) == one && own.installed(Path::new("x")));
        assert!(Llm::own("auto").is_none() && Llm::own("gemma-4-12b").is_none());
        std::fs::remove_dir_all(folder).unwrap();
        assert!(!own.installed(Path::new("x")));
    }

    #[test]
    fn what_is_here() {
        let home = std::env::temp_dir().join(format!("luna_llms_{}", std::process::id()));
        std::fs::create_dir_all(SMALL.path(&home).parent().unwrap()).unwrap();
        std::fs::create_dir_all(home.join("llama")).unwrap();
        assert!(!SMALL.installed(&home) && llama(&home).is_none());
        // with the name of a whole one, but another size
        std::fs::write(SMALL.path(&home), "x").unwrap();
        assert!(!SMALL.installed(&home));
        // takes no room in the disk
        let file = std::fs::File::create(SMALL.path(&home)).unwrap();
        if file.set_len(SMALL.size()).is_ok() {
            assert!(SMALL.installed(&home));
        }
        drop(file);
        std::fs::write(home.join("llama/llama-server.exe"), "x").unwrap();
        assert_eq!(llama(&home), Some(home.join("llama").join("llama-server.exe")));
        std::fs::remove_dir_all(home).unwrap();
    }
}
