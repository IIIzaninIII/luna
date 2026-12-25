//! The time, the date and the day of the week.

use luna_common::process::local_time;

use super::day::Day;

/// "14h05".
pub fn time(hour: u16, minute: u16) -> String {
    if minute == 0 { format!("{hour}h") } else { format!("{hour}h{minute:02}") }
}

/// Now, or the day of today, in a sentence.
pub fn say(what: &str) -> Result<String, String> {
    let t = local_time();
    sentence(what, Day::today(), t.wHour, t.wMinute)
}

fn sentence(what: &str, today: Day, hour: u16, minute: u16) -> Result<String, String> {
    Ok(match what {
        "time" => format!("{} {}.", if hour < 2 { "É" } else { "São" }, time(hour, minute)),
        "date" => format!("Hoje é {}, {}.", today.week(), today.text()),
        "weekday" => format!("Hoje é {}.", today.week()),
        _ => return Err(format!("no {what:?}")),
    })
}

/// Goes with the day of today, or the model counts the days by itself, and gets it wrong.
pub const NO_SUMS: &str = "De outro dia, não faça a conta: chame de novo com ele em date.";

pub const AGAIN: &str = ": chame de novo";

/// For the model to answer with: today and now, or another day and how far it is.
pub fn look(date: &str) -> String {
    let (t, today) = (local_time(), Day::today());
    let now = format!("{}, {}, {}", today.week(), today.text(), time(t.wHour, t.wMinute));
    if date.trim().is_empty() { format!("{now}. {NO_SUMS}") } else { other(date, today, &now) }
}

fn other(date: &str, today: Day, now: &str) -> String {
    let next = match Day::read(date, today) {
        Some(day) if day == today => format!("é hoje, {now}"),
        Some(day) => distance(day, today),
        None => return format!("não sei que dia é esse{AGAIN} com o dia e o mês. Hoje é {now}"),
    };
    // "que dia da semana foi 7 de setembro?" is about the last one
    let last = Day::last(date, today).map(|day| format!(". O último: {}", distance(day, today)));
    next + &last.unwrap_or_default()
}

fn distance(day: Day, today: Day) -> String {
    let far = match day.0 - today.0 {
        1 => "é amanhã".into(),
        -1 => "foi ontem".into(),
        n if n > 0 => format!("daqui a {n} dias"),
        n => format!("há {} dias", -n),
    };
    format!("{}, {}, {far}", day.week(), day.text())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn as_people_say_it() {
        let day = Day::new(2027, 3, 1).unwrap();
        assert_eq!(sentence("time", day, 14, 5).unwrap(), "São 14h05.");
        assert_eq!(sentence("time", day, 1, 0).unwrap(), "É 1h.");
        assert_eq!(sentence("date", day, 0, 0).unwrap(), "Hoje é segunda-feira, 1º de março de 2027.");
        assert_eq!(sentence("weekday", day, 0, 0).unwrap(), "Hoje é segunda-feira.");
        assert!(sentence("year", day, 0, 0).is_err());
    }

    #[test]
    fn another_day() {
        let today = Day::new(2026, 12, 25).unwrap();
        assert_eq!(distance(Day(today.0 + 7), today), "sexta-feira, 1º de janeiro de 2027, daqui a 7 dias");
        assert_eq!(distance(Day(today.0 - 1), today), "quinta-feira, 24 de dezembro de 2026, foi ontem");
        assert_eq!(
            other("7 de setembro", today, ""),
            "terça-feira, 7 de setembro de 2027, daqui a 256 dias. O último: segunda-feira, 7 de setembro de 2026, há 109 dias"
        );
        assert_eq!(other("sábado", today, ""), "sábado, 26 de dezembro de 2026, é amanhã");
        assert!(other("natal", today, "sexta-feira").starts_with("é hoje, sexta-feira. O último: quinta-feira, 25"));
        assert!(look("").contains(" de 20") && look("meu aniversário").starts_with("não sei"));
    }
}
