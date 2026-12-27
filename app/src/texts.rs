//! What the window says, in English and in Portuguese.

/// Portuguese where Windows is in Portuguese, English everywhere else.
#[derive(Clone, Copy, PartialEq)]
pub enum Language {
    English,
    Portuguese,
}

impl Language {
    pub fn of_windows() -> Language {
        // the low 10 bits are the language, and the others the country
        let id = unsafe { windows_sys::Win32::Globalization::GetUserDefaultUILanguage() } & 0x3ff;
        if id == 0x16 { Language::Portuguese } else { Language::English }
    }

    pub fn pick(self, english: &'static str, portuguese: &'static str) -> &'static str {
        if self == Language::English { english } else { portuguese }
    }
}

impl Language {
    /// A number already written, with the comma of Portuguese.
    pub fn number(self, text: String) -> String {
        if self == Language::Portuguese { text.replace('.', ",") } else { text }
    }
}

/// The groups in front, and the settings of each.
pub const MAIN: [(&str, &str, &[&str]); 7] = [
    ("Microphone and text", "Microfone e texto", &["mic", "text", "stt-model"]),
    ("Brain", "Cérebro", &["persona", "llm", "llm-memory-gb", "llm-idle-min"]),
    ("\"Ei luna\"", "\"Ei luna\"", &["threshold", "wait-s"]),
    ("Pauses", "Pausas", &["long-silence-ms", "story-silence-ms"]),
    ("TV and other voices", "TV e outras vozes", &["far-db", "far-s"]),
    ("Recordings", "Gravações", &["no-wav", "keep", "out"]),
    ("Downloads", "Downloads", &["download-mbps"]),
];

pub const ADVANCED: [&str; 16] = [
    "turn-threshold", "pause-ms", "reask-ms", "story-after-s", "story-pause-ms", "story-reask-ms", "piece-s", "piece-max-s",
    "max-s", "min-speech-ms", "min-command-ms", "pre-pad-ms", "turn-pre-ms", "vad-threshold", "no-eco", "verbose",
];

/// The personalities, as in settings.json.
pub const PERSONAS: [(&str, &str, &str); 4] = [
    ("warm", "Warm and direct", "Calorosa e direta"),
    ("playful", "Good-humored", "Bem-humorada"),
    ("brief", "Only the essential", "Só o essencial"),
    ("formal", "Formal and neutral", "Formal e neutra"),
];

/// Of the memory, in the order of luna_common::memory.
pub const SUBJECTS: [(&str, &str); 5] =
    [("You", "Você"), ("People", "Pessoas"), ("Tastes", "Gostos"), ("Routine", "Rotina"), ("Projects", "Projetos")];
pub const KINDS: [(&str, &str); 7] = [
    ("Passwords and codes", "Senhas e códigos"),
    ("Documents", "Documentos"),
    ("Cards and bank accounts", "Cartões e contas de banco"),
    ("Health", "Saúde"),
    ("Money", "Dinheiro"),
    ("Address and telephone", "Endereço e telefone"),
    ("Other people", "Outras pessoas"),
];
/// None of those.
pub const COMMON: (&str, &str) = ("Common", "Comum");
/// As in settings.json.
pub const MAY: [(&str, &str, &str); 4] = [
    ("never", "Never", "Nunca"),
    ("ask", "Ask first", "Perguntar antes"),
    ("mark", "Keep, as sensitive", "Guardar como sensível"),
    ("keep", "Keep", "Guardar"),
];

/// The label and the explanation of a setting: in English, and then in Portuguese.
#[rustfmt::skip]
pub fn of(key: &str) -> Option<[&'static str; 4]> {
    Some(match key {
        "mic" => ["Microphone", "", "Microfone", ""],
        "text" => ["Write what was said", "Off, Luna only cuts the command out of the audio.",
            "Escrever o que foi dito", "Desligado, a Luna só recorta o comando do áudio."],
        "stt-model" => ["Speech model", "The 2B one gets more right. The Nano one is lighter, with about twice the errors.",
            "Modelo de voz", "O 2B acerta mais. O Nano é mais leve, com cerca do dobro de erros."],
        "persona" => ["Personality", "For what she says by herself. The ready answers, like the time, are always the same.",
            "Personalidade", "Vale para o que ela conversa. As respostas prontas, como a hora, são sempre iguais."],
        "llm" => ["Language model", "Automatic uses the best one, or the smaller one when there is little free memory.",
            "Modelo de linguagem", "O automático usa o melhor, ou o menor quando há pouca memória livre."],
        "llm-memory-gb" => ["Memory it may use", "For the automatic choice. The best one takes 8 GB: with less, it uses the smaller one, if it is here.",
            "Memória que ele pode usar", "Para a escolha automática. O melhor usa 8 GB: com menos, ela usa o menor, se ele estiver aqui."],
        "llm-idle-min" => ["Leave the GPU free after", "With nobody calling Luna for this long. In full screen, it leaves at once. 0 is never.",
            "Soltar a placa de vídeo após", "Sem ninguém chamar a Luna por esse tempo. Em tela cheia, solta na hora. 0 é nunca."],
        "download-mbps" => ["Speed limit", "For the others to go on using the internet. It counts from the next download. 0 is no limit.",
            "Limite de velocidade", "Para os outros continuarem usando a internet. Vale a partir do próximo download. 0 é sem limite."],
        "threshold" => ["Certainty to wake", "Lower, Luna wakes more easily, and by mistake more often too.",
            "Certeza para acordar", "Mais baixo, a Luna acorda com mais facilidade, e também mais vezes por engano."],
        "wait-s" => ["Wait for the command", "With nothing said for this long after \"ei luna\", Luna gives up.",
            "Espera pelo comando", "Sem nada dito por esse tempo depois do \"ei luna\", a Luna desiste."],
        "long-silence-ms" => ["Silence that ends a command", "Luna usually ends it sooner, when the sentence sounds complete.",
            "Silêncio que encerra o comando", "Em geral a Luna encerra antes, quando a frase parece completa."],
        "story-silence-ms" => ["Silence that ends a long speech", "The same, for who has been speaking for some time.",
            "Silêncio que encerra uma fala longa", "O mesmo, para quem já está falando há algum tempo."],
        "far-db" => ["How much weaker the TV is", "Voices this much weaker than yours do not keep the command open. 0 turns it off.",
            "Quanto a TV é mais fraca", "Vozes mais fracas que a sua nessa medida não seguram o comando aberto. 0 desliga."],
        "far-s" => ["Time with only the TV", "With only those voices for this long, the command ends. 0 turns it off.",
            "Tempo só com a TV", "Só com essas vozes por esse tempo, o comando termina. 0 desliga."],
        "no-wav" => ["Keep the audio of the commands", "", "Guardar o áudio dos comandos", ""],
        "keep" => ["How many to keep", "The oldest ones are deleted. 500 MB at most.",
            "Quantos guardar", "Os mais antigos são apagados. No máximo 500 MB."],
        "out" => ["Folder", "Without a full path, it is in the folder Luna is opened from.",
            "Pasta", "Sem o caminho completo, fica na pasta de onde a Luna é aberta."],
        "turn-threshold" => ["Certainty that the sentence ended", "Lower, it answers sooner, and cuts more hesitations in the middle.",
            "Certeza de que a frase acabou", "Mais baixo, responde antes, e corta mais hesitações no meio."],
        "pause-ms" => ["Pause that is looked at", "After this much silence, Luna checks whether the sentence ended.",
            "Pausa que é avaliada", "Depois desse silêncio, a Luna vê se a frase acabou."],
        "reask-ms" => ["Look again after", "In ms, with commas between them, or none.",
            "Avaliar de novo após", "Em ms, separados por vírgula, ou none para nunca."],
        "story-after-s" => ["A long speech starts at", "Past this much speech, the pauses of a long speech are the ones that count.",
            "Uma fala longa começa em", "Depois desse tempo de fala, valem as pausas de fala longa."],
        "story-pause-ms" => ["Pause that is looked at, in a long speech", "",
            "Pausa que é avaliada, na fala longa", ""],
        "story-reask-ms" => ["Look again after, in a long speech", "In ms, with commas between them, or none.",
            "Avaliar de novo após, na fala longa", "Em ms, separados por vírgula, ou none para nunca."],
        "piece-s" => ["Length of a piece", "Long speech comes in pieces, cut at the first pause after this.",
            "Tamanho de um pedaço", "A fala longa vem em pedaços, cortados na primeira pausa depois desse tempo."],
        "piece-max-s" => ["Longest piece", "With no pause until then, it is cut at the quietest moment.",
            "Maior pedaço", "Sem pausa até aí, o corte é no momento mais silencioso."],
        "max-s" => ["Longest command", "0 is no limit.", "Maior comando", "0 é sem limite."],
        "min-speech-ms" => ["Speech that opens a command", "", "Fala que abre um comando", ""],
        "min-command-ms" => ["Shortest command", "With less speech than this, Luna waits for more before ending it. 0 turns it off.",
            "Menor comando", "Com menos fala que isso, a Luna espera mais um pouco antes de encerrar. 0 desliga."],
        "pre-pad-ms" => ["Audio kept before the speech", "", "Áudio guardado antes da fala", ""],
        "turn-pre-ms" => ["Audio before the speech, for the end of the sentence", "",
            "Áudio antes da fala, para avaliar o fim da frase", ""],
        "vad-threshold" => ["Certainty that it is a voice", "Lower, it hears weaker voices, and more noise.",
            "Certeza de que é voz", "Mais baixo, ouve vozes mais fracas, e mais ruído."],
        "no-eco" => ["Save energy", "Low priority and less memory while Luna only listens.",
            "Economizar energia", "Prioridade baixa e menos memória enquanto a Luna só escuta."],
        "verbose" => ["Show the highest score every 10 s", "To see how close Luna was to waking.",
            "Mostrar a maior nota a cada 10 s", "Para ver o quanto faltou para a Luna acordar."],
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_setting_is_in_the_window_once() {
        let mut shown: Vec<&str> = MAIN.iter().flat_map(|g| g.2).chain(&ADVANCED).copied().collect();
        // those of the models and of the memory have their own places
        let own = |k: &&str| *k == "llm-files" || k.starts_with("memory");
        let mut all: Vec<&str> = luna_common::settings::all().map(|s| s.0).filter(|k| !own(k)).collect();
        shown.sort_unstable();
        all.sort_unstable();
        assert_eq!(shown, all);
        let luna_common::settings::Kind::Choice(_, personas) = luna_common::settings::BRAIN[0].1 else { panic!() };
        assert_eq!(personas, PERSONAS.map(|p| p.0));
        let settings: Vec<&str> = luna_common::settings::all().map(|s| s.0).filter(|k| k.starts_with("memory")).collect();
        let kinds = luna_common::memory::KINDS.map(|k| format!("memory-{}", k.0));
        assert_eq!(settings, [vec!["memory"], kinds.iter().map(String::as_str).collect(), vec!["memory-blocked", "memory-alone", "memory-follow-up"]].concat());
        for key in all {
            let [en, en_help, pt, pt_help] = of(key).unwrap();
            assert!(!en.is_empty() && !pt.is_empty() && en_help.is_empty() == pt_help.is_empty(), "{key}");
        }
    }
}
