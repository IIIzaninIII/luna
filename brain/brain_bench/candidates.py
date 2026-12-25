"""The candidates: where each one comes from, pinned, and what turns its reasoning off (or as low as it goes)."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODELS = ROOT.parents[1] / "models" / "llm"  # git-ignored, next to what install.ps1 downloads


@dataclass(frozen=True)
class Candidate:
    repo: str
    revision: str
    files: list[tuple[str, int, str]]  # path in the repository, bytes, SHA-256; the first one is the one to open
    quiet: dict = field(default_factory=dict)  # chat template arguments: no reasoning, or the least it has
    thinks: bool = False  # it reasons even so: needs more tokens
    slow: bool = False  # does not fit in the memory, and reads the SSD all the time

    def path(self, name: str) -> Path:
        return MODELS / name / Path(self.files[0][0]).name

    @property
    def size(self) -> int:
        return sum(size for _, size, _ in self.files)


NO_THINKING = {"enable_thinking": False}

# In the order they are downloaded and run: from the ones that fit on the GPU to the ones that do not fit at all.
CANDIDATES = {
    "granite-4.2-8b": Candidate(
        "ibm-granite/granite-4.2-8b-GGUF",
        "40810e10af3567962da08f06a982d795f4238bd5",
        [
            ("granite-4.2-8b-Q5_K_M.gguf", 6253887616, "074ac7ee98b1703674657a65051caebe188d543656e0ad71eb1f6bb3ae063407"),
        ],
        NO_THINKING,
    ),
    "qwen3.5-9b": Candidate(
        "unsloth/Qwen3.5-9B-GGUF",
        "3885219b6810b007914f3a7950a8d1b469d598a5",
        [
            ("Qwen3.5-9B-Q5_K_M.gguf", 6577841376, "dc2a39aef291f91a9116ad214058da0d86eb648743a124bd8c333787c4b9c91c"),
        ],
        NO_THINKING,
    ),
    "gemma-4-12b": Candidate(
        "google/gemma-4-12B-it-qat-q4_0-gguf",
        "29d097773436b69ff9feafd636ab4cf873786537",
        [
            ("gemma-4-12b-it-qat-q4_0.gguf", 6975879296, "93567e57a8fe10b23569b9d9ec38cd005deedf71e29477c421a4b83f418a538b"),
        ],
        NO_THINKING,
    ),
    "ministral-3-14b": Candidate(
        "mistralai/Ministral-3-14B-Instruct-2512-GGUF",
        "74fac473c43357d7fb2671713608183cc72496d0",
        [
            ("Ministral-3-14B-Instruct-2512-Q4_K_M.gguf", 8239593024, "824e0f3373e69b84f2cae46fdcb9bd1ebc6ab3bfc7acc125d818b7b8178cc613"),
        ],
    ),
    "minicpm5-15b": Candidate(
        "openbmb/MiniCPM5-15B-A2.5B-GGUF",
        "b88a7997e986940c7c55bb6f584ff73d2322ae66",
        [
            ("MiniCPM5-15B-A2.5B-Q4_K_M.gguf", 9115883936, "658e7b698a9ad0a7bd061b9a676a48c5c6acc0cf8bb98e327d6b3c8b306cf523"),
        ],
        NO_THINKING,
    ),
    "gpt-oss-20b": Candidate(
        "ggml-org/gpt-oss-20b-GGUF",
        "41e8a94d15d62070b36cf4553a0250717ecf46b8",
        [
            ("gpt-oss-20b-MXFP4.gguf", 12109566624, "27cd6c432c7672cb812a92f611cf3ba7bbc35928262bb1e1253ff4ee6ae35901"),
        ],
        {"reasoning_effort": "low"},
        thinks=True,
    ),
    "gemma-4-26b": Candidate(
        "google/gemma-4-26B-A4B-it-qat-q4_0-gguf",
        "d1c082be9cf3c8a514acf63b8761f4b41935842e",
        [
            ("gemma-4-26B_q4_0-it.gguf", 14439363584, "3eca3b8f6d7baf218a7dd6bba5fb59a56ee25fe2d567b6f5f589b4f697eca51d"),
        ],
        NO_THINKING,
    ),
    "lfm2.5-24b": Candidate(
        "LiquidAI/LFM2.5-24B-A2B-GGUF",
        "d790f111166905bfb36a81e12a403701ac23a1ca",
        [
            ("LFM2.5-24B-A2B-QAD-Q4_0.gguf", 13578190880, "d1c03f73ecaf61017d70419eec9e5dc0b05d50ae26c23d522829b934fbabf8a5"),
        ],
        thinks=True,
    ),
    "qwen3.8-27b": Candidate(
        "unsloth/Qwen3.8-27B-GGUF",
        "4af51b3542f775b0a8e4b310bfb3f17e01c306c9",
        [
            ("Qwen3.8-27B-UD-IQ4_XS.gguf", 14352911264, "4b194b34ecec99fdfb74caef84445ccd01c987de87d96ae8ca50dc434b4b0a38"),
        ],
        NO_THINKING,
    ),
    "muse-glimmer-1.5": Candidate(
        "meta-models/Muse-Glimmer-1.5-30B-GGUF",
        "916bf4e6737f6e99751310a7d4c569f21da516aa",
        [
            ("Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf", 15686273440, "ded20b3bb3e98b9872a53e6e4c59b4b2e4c77d793c9559ac5c534d415addeb91"),
        ],
        {"reasoning_effort": "low"},
        thinks=True,
    ),
    "inkling-2-mini": Candidate(
        "unsloth/Inkling-2-Mini-GGUF",
        "8078d149286eec7193795413b9e0643da6d11fa1",
        [
            ("Inkling-2-Mini-UD-Q4_K_M.gguf", 16610544608, "78fcedcf93c5d1bfe83e225513b71392bb52259be0eaa5f8899c856a2e5834ae"),
        ],
        {"reasoning_effort": 0.0},
        thinks=True,
    ),
    "qwen4-35b": Candidate(
        "unsloth/Qwen4-35B-A3B-GGUF",
        "3260a77d6f04ad2a5b227b1915b6a1d148140fad",
        [
            ("UD-Q3_K_XL/Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf", 19360743520, "8f74f0d5a9dda914c5dc2046249002d529cdbb84155559514921779d68b61810"),
            ("UD-Q3_K_XL/Qwen4-35B-A3B-UD-Q3_K_XL-00002-of-00002.gguf", 11520258240, "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4"),
        ],
        NO_THINKING,
    ),
    "mistral-5-nano": Candidate(
        "unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF",
        "230bd63684ec5070de38c6feecec8ce2767de429",
        [
            ("NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf", 26760020512, "72a642e0b534291b6af359d08813d31d674d33cd0c5312ee035c0dc081b55839"),
        ],
        {"reasoning_effort": "low"},
        thinks=True,
        slow=True,
    ),
    "qwen3.8-flash-next": Candidate(
        "unsloth/Qwen3.8-Flash-Next-GGUF",
        "f5d175de2cf7f720d45d6064019a81fcf056e986",
        [
            ("UD-IQ1_S/Qwen3.8-Flash-Next-UD-IQ1_S-00001-of-00003.gguf", 10946618, "df6ba2c00267aa4853231fdb203ba76b67b7eadcfb372df65842760b9efa1a8d"),
            ("UD-IQ1_S/Qwen3.8-Flash-Next-UD-IQ1_S-00002-of-00003.gguf", 37568095648, "7101e65fb6084e65c9e2c678291d8b6b62dfcce89c422958633cf5585a68cbb6"),
            ("UD-IQ1_S/Qwen3.8-Flash-Next-UD-IQ1_S-00003-of-00003.gguf", 28800138432, "05716382c280d999b81afff92b2d527fadbfd926ac225ffdc273f2d1d13331c6"),
        ],
        NO_THINKING,
        slow=True,
    ),
}
