//! What Luna remembers with nobody asking her to. When the conversation stops, the model reads it once more and says what is
//! worth keeping. Nobody waits for that, and it ends as soon as somebody speaks.

use std::sync::Mutex;

use luna_common::{json, note, process, send};
use serde_json::Value;

use crate::heard::Heard;
use crate::llm::{self, Address, Call, Stop};
use crate::talk::{self, Talk};
use crate::think::Thought;
use crate::tools::Tools;
use crate::tools::day::Day;

/// What it thinks included.
const TOKENS: u32 = 700;

/// Whether there may be something to remember in it. What was asked of a tool has an end of its own, and what comes out of
/// Spotify may not be learned from.
pub fn worth(heard: &Heard, thought: &Thought) -> bool {
    let clear = matches!(heard, Heard::Ask { unsure: false, lost: false, .. });
    let calls = thought.replies.iter().flat_map(|r| &r.calls);
    clear && thought.answer.is_some() && calls.map(|c| c.0.as_str()).all(|c| ["datetime", "recall"].contains(&c))
}

/// It is the last message, after the same ones that the next question will have, for the model not to read them again.
/// `about`: what is in the memory about it, and that the model does not always read.
fn note(new: &[String], about: Option<&str>, today: Day) -> String {
    let said: String = new.iter().map(|t| format!("- {t}\n")).collect();
    let about = about.map(|a| format!("[{a}]\n")).unwrap_or_default();
    format!(
        "[ninguém falou: a conversa parou. Não responda: só veja se algo do que o usuário acabou de contar deve ir para a \
         memória. Hoje é {}, {}]\n{about}O que ele disse:\n{said}\n\
         Chame remember para cada fato que ele afirmou sobre a vida dele e que ainda vai ser útil daqui a um mês: quem ele é, \
         pessoas e bichos dele, gostos, rotina, trabalho, estudos, projetos e planos marcados. Escreva cada um inteiro, como ele \
         diria: \"Meu cachorro se chama Vento\".\n\
         - Não guarde pedidos, perguntas, dúvidas, hipóteses, brincadeiras, personagens, o que ele sente ou faz só agora, assuntos gerais, nem \
         o que foi você quem disse.\n\
         - Não repita o que já está na memória. Se algo de lá deixou de ser verdade, ponha o fato antigo em \
         replaces. Se os dois são verdade, não ponha.\n\
         - Se deixa de valer em um dia certo, como uma viagem ou uma prova, termine o fato com o último dia, assim: \"Tenho prova \
         de alemão (até 2026-03-15)\". Não escreva \"amanhã\" nem \"semana que vem\".\n\
         - Na dúvida, não guarde. Se não há nada, que é o mais comum, chame só ignore.",
        today.week(),
        today.text(),
    )
}

/// What the model wants to keep.
pub fn ask(
    model: &Address,
    list: &Value,
    before: &[Value],
    new: &[String],
    about: Option<&str>,
    today: Day,
    until: (&Stop, u64),
) -> Result<Vec<Call>, String> {
    let messages = [before, &[talk::user(&note(new, about, today))]].concat();
    llm::aside(model, &messages, list, TOKENS, until).map(|reply| reply.calls)
}

/// Whether there is something new to look at.
pub fn waits(talk: &Mutex<Talk>, tools: &Tools) -> bool {
    !talk.lock().unwrap().told(false).is_empty() && tools.learns(true)
}

/// Looks at what is new, and gives what to ask the user about. `seen`: how many times somebody had spoken when it was decided.
pub fn look(
    model: &Address,
    list: &Value,
    talk: &Mutex<Talk>,
    tools: &Tools,
    stop: &Stop,
    seen: u64,
) -> Result<Option<String>, String> {
    let read = |tools: &Tools| {
        let mut talk = talk.lock().unwrap();
        // it may have been forgotten, or changed in the window
        if tools.forgot() {
            talk.clear();
        }
        (talk::with_memory(talk.messages(), tools.memory()), talk.told(false), talk.told(true))
    };
    let start = std::time::Instant::now();
    let (before, new, told) = read(tools);
    if new.is_empty() {
        return Ok(None);
    }
    let today = Day::today();
    let calls = ask(model, list, &before, &new, tools.remembers(&new.join(" ")).as_deref(), today, (stop, seen));
    if stop.now() != seen {
        // later, with what is being said now
        note!("{} somebody spoke: it will look for what to remember later", process::now());
        return Ok(None);
    }
    talk.lock().unwrap().looked(&new);
    let learned = match calls.and_then(|calls| tools.learn(&calls, &new, &told, today)) {
        Ok(learned) => learned,
        Err(e) => {
            note!("{} looking for what to remember failed: {e}", process::now());
            return Ok(None);
        }
    };
    note!("{} remembered {} thing(s) alone ({:.2} s)", process::now(), learned.kept.len(), start.elapsed().as_secs_f64());
    for (text, corrected) in &learned.kept {
        send(&format!("{{\"kept\": true, \"corrected\": {corrected}, \"text\": {}}}", json::text(text)))?;
    }
    if !learned.kept.is_empty() {
        // what the model always reads changed: for the next question not to wait for that
        let _ = llm::aside(model, &[read(tools).0, vec![talk::user("Oi.")]].concat(), list, 1, (stop, seen));
    }
    Ok(learned.question)
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;
    use crate::llm::tests::{delta, end, events, server};
    use crate::talk::{luna, user};
    use crate::tools::memory::{Memory, Rules};
    use crate::tools::tests::Fake;

    fn tools(saved: Value) -> Tools {
        Tools::new(Fake::default(), None, Some(Memory::open(None, Rules::read(saved.as_object().unwrap()))))
    }

    fn calls(all: &[Value]) -> String {
        let one = |(i, args): (usize, &Value)| {
            let name = if args.is_null() { "ignore" } else { "remember" };
            json!({"index": i, "function": {"name": name, "arguments": args.to_string().replace("null", "{}")}})
        };
        let all: Vec<Value> = all.iter().enumerate().map(one).collect();
        events(&[delta(json!({"tool_calls": all})), end("tool_calls")])
    }

    fn fact(text: &str, kind: &str) -> Value {
        json!({"fact": text, "subject": "user", "kind": kind})
    }

    fn told(all: &[&str]) -> Mutex<Talk> {
        let mut talk = Talk::new("", true);
        for text in all {
            talk.add(vec![user(text), luna("Que legal!")]);
            talk.tell(text);
        }
        Mutex::new(talk)
    }

    #[test]
    fn what_matters_is_kept_once() {
        let tools = tools(json!({}));
        let talk = told(&["Adotei um cachorro, o Vento.", "Eu tenho asma, sabia?"]);
        let kept =
            calls(&[fact("Meu cachorro se chama Vento", "none"), fact("Tenho asma", "health"), fact("Gosto de praia", "none")]);
        let (model, asked) = server(vec![kept, events(&[delta(json!({"content": "Oi"})), end("length")])]);
        let stop = Stop::default();
        assert!(waits(&talk, &tools));
        assert_eq!(look(&model, &json!([]), &talk, &tools, &stop, 0), Ok(None));
        // what nobody said is not there, and what is sensitive is marked
        let always = tools.memory().unwrap();
        assert!(always.contains("Vento") && always.contains("saúde (1)") && !always.contains("praia"), "{always}");
        assert!(!waits(&talk, &tools) && talk.lock().unwrap().messages().len() == 5);
        let asked = asked.join().unwrap();
        assert!(asked[0].contains("- Adotei um cachorro, o Vento.\\n- Eu tenho asma, sabia?"), "{}", asked[0]);
        // the next question finds all of it already read
        assert!(asked[1].contains("- Meu cachorro se chama Vento") && asked[1].contains("\"max_tokens\":1,"));
    }

    #[test]
    fn somebody_speaks() {
        let (tools, talk, stop) = (tools(json!({})), told(&["Adotei um cachorro, o Vento."]), Stop::default());
        // before it asks, and while it waits
        let (model, _) = server(vec![]);
        stop.stop();
        assert_eq!(look(&model, &json!([]), &talk, &tools, &stop, 0), Ok(None));
        let silent = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let model = Address { port: silent.local_addr().unwrap().port(), ..model };
        let start = std::time::Instant::now();
        std::thread::scope(|s| {
            s.spawn(|| {
                std::thread::sleep(std::time::Duration::from_millis(300));
                stop.stop();
            });
            assert_eq!(look(&model, &json!([]), &talk, &tools, &stop, 1), Ok(None));
        });
        assert!(start.elapsed().as_millis() < 1500 && tools.memory().is_none());
        // it is still there for the next time
        assert!(waits(&talk, &tools));
    }

    /// The choices of the user are the same as for what is asked for.
    #[test]
    fn what_may_not_be_kept() {
        let said = "A minha senha é girassol azul e eu tenho asma.";
        let facts = [fact("Minha senha é girassol azul", "none"), fact("Tenho asma", "health")];
        let run = |saved: Value, facts: &[Value]| {
            let (tools, talk) = (tools(saved), told(&[said]));
            let (model, _) = server(vec![calls(facts)]);
            let question = look(&model, &json!([]), &talk, &tools, &Stop::default(), 0).unwrap();
            (question, tools)
        };
        let (question, never) = run(json!({"memory-health": "never"}), &facts);
        assert!(question.is_none() && never.memory().is_none());
        let (question, asks) = run(json!({"memory-health": "ask"}), &[fact("Tenho asma", "health")]);
        // the sentence has a password in it
        assert!(question.is_none() && asks.memory().is_none());
        let (question, asks) = run(json!({"memory-health": "ask", "memory-password": "keep"}), &facts[1..]);
        assert_eq!(question.as_deref(), Some("Guardo \"Tenho asma\"? Para confirmar, diga \"pode guardar\"."));
        assert!(asks.memory().is_none());
        asks.hear("Pode guardar.", false, true);
        assert!(asks.memory().is_some());
        let off = tools_off();
        assert!(!waits(&told(&[said]), &off));
    }

    fn tools_off() -> Tools {
        tools(json!({"memory-alone": false}))
    }

    #[test]
    fn what_is_worth_looking_at() {
        let ask = |unsure, lost| Heard::Ask { text: "x".into(), unsure, lost, follow_up: false };
        let thought = |tool: Option<&str>| Thought {
            answer: Some("Tá.".into()),
            replies: vec![llm::Reply {
                calls: tool.map(|t| (t.to_string(), json!({}))).into_iter().collect(),
                ..Default::default()
            }],
            ..Default::default()
        };
        assert!(worth(&ask(false, false), &thought(None)) && worth(&ask(false, false), &thought(Some("datetime"))));
        for tool in ["play_music", "spotify", "remember", "forget", "reminder"] {
            assert!(!worth(&ask(false, false), &thought(Some(tool))));
        }
        assert!(!worth(&ask(true, false), &thought(None)) && !worth(&ask(false, true), &thought(None)));
    }
}
