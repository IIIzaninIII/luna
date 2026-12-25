//! The time, the date and the day of the week.

use windows_sys::Win32::Foundation::SYSTEMTIME;

const DAYS: [&str; 7] = ["domingo", "segunda-feira", "terça-feira", "quarta-feira", "quinta-feira", "sexta-feira", "sábado"];
const MONTHS: [&str; 12] = [
    "janeiro", "fevereiro", "março", "abril", "maio", "junho", "julho", "agosto", "setembro", "outubro", "novembro", "dezembro",
];

pub fn tell(what: &str, t: &SYSTEMTIME) -> Result<String, String> {
    let day = DAYS[t.wDayOfWeek as usize];
    Ok(match what {
        "time" => {
            let verb = if t.wHour < 2 { "É" } else { "São" };
            let minutes = if t.wMinute == 0 { String::new() } else { format!("{:02}", t.wMinute) };
            format!("{verb} {}h{minutes}.", t.wHour)
        }
        "date" => {
            let first = if t.wDay == 1 { "º" } else { "" };
            format!("Hoje é {day}, {}{first} de {} de {}.", t.wDay, MONTHS[t.wMonth as usize - 1], t.wYear)
        }
        "weekday" => format!("Hoje é {day}."),
        _ => return Err(format!("no {what:?}")),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn as_people_say_it() {
        let mut t = SYSTEMTIME { wYear: 2027, wMonth: 3, wDay: 1, wDayOfWeek: 1, wHour: 14, wMinute: 5, wSecond: 59, wMilliseconds: 0 };
        assert_eq!(tell("time", &t).unwrap(), "São 14h05.");
        assert_eq!(tell("date", &t).unwrap(), "Hoje é segunda-feira, 1º de março de 2027.");
        assert_eq!(tell("weekday", &t).unwrap(), "Hoje é segunda-feira.");
        (t.wHour, t.wMinute, t.wDay) = (1, 0, 31);
        assert_eq!(tell("time", &t).unwrap(), "É 1h.");
        assert!(tell("date", &t).unwrap().contains(" 31 de "));
        assert!(tell("year", &t).is_err());
    }
}
