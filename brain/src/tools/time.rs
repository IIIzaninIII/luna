//! When something is, and how people say it. An instant is in seconds since 1970, in UTC: a timer goes on while the
//! computer sleeps.

use std::time::{SystemTime, UNIX_EPOCH};

use windows_sys::Win32::Foundation::SYSTEMTIME;
use windows_sys::Win32::System::Time::{SystemTimeToTzSpecificLocalTime, TzSpecificLocalTimeToSystemTime};

use super::clock;
use super::day::Day;
use crate::shortcut::{number, plain};

const DAY: i64 = 24 * 60 * 60;

pub fn now() -> i64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs() as i64)
}

fn fields(day: Day, seconds: i64) -> SYSTEMTIME {
    let (y, m, d) = day.date();
    let mut t: SYSTEMTIME = unsafe { std::mem::zeroed() };
    (t.wYear, t.wMonth, t.wDay) = (y as u16, m as u16, d as u16);
    (t.wHour, t.wMinute, t.wSecond) = ((seconds / 3600) as u16, (seconds / 60 % 60) as u16, (seconds % 60) as u16);
    t
}

/// The day, the hour and the minute here.
pub fn local(at: i64) -> (Day, u16, u16) {
    let utc = fields(Day(at.div_euclid(DAY)), at.rem_euclid(DAY));
    let mut t = utc;
    unsafe { SystemTimeToTzSpecificLocalTime(std::ptr::null(), &utc, &mut t) };
    (Day::new(t.wYear.into(), t.wMonth.into(), t.wDay.into()).unwrap_or(Day(0)), t.wHour, t.wMinute)
}

pub fn instant(day: Day, hour: u16, minute: u16) -> i64 {
    let here = fields(day, i64::from(hour) * 3600 + i64::from(minute) * 60);
    let mut t = here;
    unsafe { TzSpecificLocalTimeToSystemTime(std::ptr::null(), &here, &mut t) };
    let day = Day::new(t.wYear.into(), t.wMonth.into(), t.wDay.into()).unwrap_or(Day(0));
    day.0 * DAY + i64::from(t.wHour) * 3600 + i64::from(t.wMinute) * 60
}

/// "amanhã, às 9h".
pub fn when(at: i64, now: i64) -> String {
    let ((day, hour, minute), (today, ..)) = (local(at), local(now));
    let day = match day.0 - today.0 {
        0 => "hoje".into(),
        1 => "amanhã".into(),
        -1 => "ontem".into(),
        // the year is only said when it is another one
        _ if day.date().0 == today.date().0 => format!("{}, {}", day.week(), day.text().rsplit_once(" de ").unwrap().0),
        _ => format!("{}, {}", day.week(), day.text()),
    };
    format!("{day}, {} {}", if hour == 1 { "à" } else { "às" }, clock::time(hour, minute))
}

/// "1 hora e 15 minutos".
pub fn spell(seconds: i64) -> String {
    let part = |n: i64, one: &str| (n > 0).then(|| format!("{n} {one}{}", if n == 1 { "" } else { "s" }));
    let parts: Vec<String> = [part(seconds / 3600, "hora"), part(seconds / 60 % 60, "minuto"), part(seconds % 60, "segundo")]
        .into_iter()
        .flatten()
        .collect();
    match &parts[..] {
        [] => "0 segundos".into(),
        [one] => one.clone(),
        [before @ .., last] => format!("{} e {last}", before.join(", ")),
    }
}

/// "faltam 12 minutos". The seconds only matter close to the end.
pub fn left(seconds: i64) -> String {
    let seconds = seconds.max(1);
    let round = if seconds > 120 { (seconds + 59) / 60 * 60 } else { seconds };
    let text = spell(round);
    format!("{} {text}", if text.starts_with("1 ") && !text.contains(" e ") { "falta" } else { "faltam" })
}

/// "uma hora e quinze", "meia hora" or "2 minutos e meio", in seconds.
pub fn length(said: &str) -> Option<i64> {
    let said = plain(said);
    if said == "meia hora" {
        return Some(30 * 60);
    }
    let (mut total, mut last) = (0, 0);
    // "trinta e cinco minutos" is one number, and "uma hora e quinze" two of them
    let words: Vec<&str> = said.split(' ').collect();
    let mut count: Vec<&str> = Vec::new();
    for (i, word) in words.iter().enumerate() {
        let unit = match *word {
            "hora" | "horas" => 3600,
            "minuto" | "minutos" => 60,
            "segundo" | "segundos" => 1,
            _ => {
                count.push(word);
                continue;
            }
        };
        if last != 0 && count.first() == Some(&"e") {
            count.remove(0);
        }
        // from the larger to the smaller, each of them once
        if last != 0 && unit >= last {
            return None;
        }
        total += i64::from(number(&count.join(" "))?) * unit;
        count.clear();
        last = unit;
        if i + 1 == words.len() {
            return Some(total);
        }
    }
    // what comes after the last unit: "e meia", or how many of the next one
    match (&count[..], last) {
        (["e", "meia" | "meio"], 60 | 3600) => Some(total + last / 2),
        (["e", rest @ ..], 60 | 3600) => Some(total + i64::from(number(&rest.join(" ")).filter(|n| *n < 60)?) * last / 60),
        _ => None,
    }
}

/// The hour and the minute, as a model writes them: "09:00", "9h30", "21".
pub fn hour(said: &str) -> Option<(u16, u16)> {
    let said = said.trim().trim_end_matches(['h', 'H']);
    let (hour, minute) = said.split_once([':', 'h', 'H']).unwrap_or((said, "0"));
    let (hour, minute) = (hour.trim().parse().ok()?, minute.trim().parse().ok()?);
    // some write midnight as the end of the day
    let hour = if hour == 24 && minute == 0 { 0 } else { hour };
    (hour < 24 && minute < 60).then_some((hour, minute))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn here_and_in_utc() {
        for days in [0, 90, 180, 270] {
            let day = Day(Day::today().0 + days);
            for (h, m) in [(0, 0), (9, 0), (23, 59)] {
                assert_eq!(local(instant(day, h, m)), (day, h, m));
            }
        }
        assert!((instant(Day::today(), 0, 0)..=instant(Day(Day::today().0 + 1), 0, 0)).contains(&now()));
    }

    #[test]
    fn as_people_say_when() {
        let today = Day::new(2026, 12, 25).unwrap();
        let now = instant(today, 14, 0);
        for (days, h, m, said) in [
            (0, 20, 0, "hoje, às 20h"),
            (1, 9, 30, "amanhã, às 9h30"),
            (4, 1, 0, "terça-feira, 29 de dezembro, à 1h"),
            (7, 15, 0, "sexta-feira, 1º de janeiro de 2027, às 15h"),
        ] {
            assert_eq!(when(instant(Day(today.0 + days), h, m), now), said);
        }
    }

    #[test]
    fn how_long() {
        for (said, seconds) in [
            ("10 minutos", 600),
            ("noventa segundos", 90),
            ("meia hora", 1800),
            ("uma hora", 3600),
            ("uma hora e meia", 5400),
            ("uma hora e quinze", 4500),
            ("trinta e cinco minutos", 2100),
            ("1 hora e 5 minutos", 3900),
            ("dois minutos e meio", 150),
            ("uma hora, vinte minutos e dez segundos", 4810),
        ] {
            assert_eq!(length(said), Some(seconds), "{said}");
        }
        for said in [
            "",
            "minutos",
            "dez",
            "dez minutos e uma hora",
            "dez minutos e",
            "minutos dez",
            "dez segundos e meio",
            "dez minutos pro bolo",
        ] {
            assert_eq!(length(said), None, "{said}");
        }
        for (seconds, text) in
            [(600, "10 minutos"), (3600, "1 hora"), (4500, "1 hora e 15 minutos"), (3661, "1 hora, 1 minuto e 1 segundo")]
        {
            assert_eq!(spell(seconds), text);
        }
        for (seconds, text) in
            [(0, "falta 1 segundo"), (61, "faltam 1 minuto e 1 segundo"), (60, "falta 1 minuto"), (700, "faltam 12 minutos")]
        {
            assert_eq!(left(seconds), text);
        }
    }

    #[test]
    fn hours_as_models_write_them() {
        for (said, time) in
            [("09:00", (9, 0)), ("9:30", (9, 30)), ("20h", (20, 0)), ("7h15", (7, 15)), ("21", (21, 0)), ("24:00", (0, 0))]
        {
            assert_eq!(hour(said), Some(time), "{said}");
        }
        for said in ["", "25:00", "9:75", "cedo", "-1:00"] {
            assert_eq!(hour(said), None, "{said}");
        }
    }
}
