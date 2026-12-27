//! Days as people say them. The model does not do these sums: it gets them wrong.

use luna_common::process::local_time;

use crate::shortcut::{number, plain};

pub const WEEK: [&str; 7] =
    ["domingo", "segunda-feira", "terça-feira", "quarta-feira", "quinta-feira", "sexta-feira", "sábado"];
pub const MONTHS: [&str; 12] = [
    "janeiro",
    "fevereiro",
    "março",
    "abril",
    "maio",
    "junho",
    "julho",
    "agosto",
    "setembro",
    "outubro",
    "novembro",
    "dezembro",
];

/// Without what people say around a day.
fn bare(said: &str) -> &str {
    let mut out = said.trim_end_matches(" que vem");
    for before in ["no ", "na ", "o ", "a ", "proximo ", "proxima ", "dia "] {
        out = out.strip_prefix(before).unwrap_or(out);
    }
    out
}

/// "7 de setembro de 2027" is 7, 9 and 2027.
fn numbers(said: &str) -> Option<Vec<i64>> {
    let number = |word: &str| {
        let month = MONTHS.iter().position(|m| plain(m) == word).map(|i| i as i64 + 1);
        let first = ["primeiro", "1o"].contains(&word).then_some(1);
        month.or(first).or_else(|| word.parse().ok())
    };
    said.split(' ').filter(|w| *w != "de").map(number).collect()
}

/// In days since 1970-01-01.
#[derive(Clone, Copy, Debug, PartialEq, PartialOrd)]
pub struct Day(pub i64);

impl Day {
    pub fn today() -> Day {
        let t = local_time();
        Day::new(t.wYear.into(), t.wMonth.into(), t.wDay.into()).unwrap_or(Day(0))
    }

    /// None if there is no such day.
    pub fn new(year: i64, month: i64, day: i64) -> Option<Day> {
        // the year starts in March, for the day that comes and goes to be the last
        let (y, m) = if month > 2 { (year, month - 3) } else { (year - 1, month + 9) };
        let in_year = (153 * m + 2) / 5 + day - 1;
        let since = 365 * y + y.div_euclid(4) - y.div_euclid(100) + y.div_euclid(400) + in_year - 719_468;
        let out = Day(since);
        ((1..=12).contains(&month) && out.date() == (year, month, day)).then_some(out)
    }

    /// Year, month and day.
    pub fn date(self) -> (i64, i64, i64) {
        let since = self.0 + 719_468;
        let of_400 = since.rem_euclid(146_097);
        let year = (of_400 - of_400 / 1460 + of_400 / 36_524 - of_400 / 146_096) / 365;
        let in_year = of_400 - (365 * year + year / 4 - year / 100);
        let m = (5 * in_year + 2) / 153;
        let month = if m < 10 { m + 3 } else { m - 9 };
        let year = year + 400 * since.div_euclid(146_097) + i64::from(month <= 2);
        (year, month, in_year - (153 * m + 2) / 5 + 1)
    }

    /// "2026-09-02".
    pub fn iso(self) -> String {
        let (y, m, d) = self.date();
        format!("{y:04}-{m:02}-{d:02}")
    }

    /// 0 is Sunday.
    pub fn of_week(self) -> usize {
        (self.0 + 4).rem_euclid(7) as usize
    }

    pub fn week(self) -> &'static str {
        WEEK[self.of_week()]
    }

    /// "1º de março de 2027".
    pub fn text(self) -> String {
        let (year, month, day) = self.date();
        let first = if day == 1 { "º" } else { "" };
        format!("{day}{first} de {} de {year}", MONTHS[month as usize - 1])
    }

    fn easter(year: i64) -> Option<Day> {
        let (a, b, c) = (year % 19, year / 100, year % 100);
        let h = (19 * a + b - b / 4 - (b - (b + 8) / 25 + 1) / 3 + 15) % 30;
        let l = (32 + 2 * (b % 4) + 2 * (c / 4) - h - c % 4) % 7;
        let n = h + l - 7 * ((a + 11 * h + 22 * l) / 451) + 114;
        Day::new(year, n / 31, n % 31 + 1)
    }

    /// What comes every year, in this one: "7 de setembro", "natal", "carnaval".
    fn in_year(said: &str, year: i64) -> Option<Day> {
        let from_easter = |days| Some(Day(Day::easter(year)?.0 + days));
        let second_sunday = |month| Day::new(year, month, 1).map(|d| Day(d.0 + (7 - d.of_week() as i64) % 7 + 7));
        match said {
            "ano novo" => Day::new(year, 1, 1),
            "carnaval" => from_easter(-47),
            "sexta feira santa" => from_easter(-2),
            "pascoa" => from_easter(0),
            "das maes" => second_sunday(5),
            "corpus christi" => from_easter(60),
            "dos namorados" => Day::new(year, 6, 12),
            "dos pais" => second_sunday(8),
            "das criancas" => Day::new(year, 10, 12),
            "vespera de natal" => Day::new(year, 12, 24),
            "natal" => Day::new(year, 12, 25),
            "reveillon" | "vespera de ano novo" => Day::new(year, 12, 31),
            _ => match numbers(said)?[..] {
                [d, m] => Day::new(year, m, d),
                _ => None,
            },
        }
    }

    /// The last time it was, of what comes every year.
    pub fn last(said: &str, today: Day) -> Option<Day> {
        let year = today.date().0;
        (year - 8..=year).rev().filter_map(|y| Day::in_year(bare(&plain(said)), y)).find(|day| *day < today)
    }

    /// The day that was said: with no month or no year, the next one.
    pub fn read(said: &str, today: Day) -> Option<Day> {
        let said = plain(said);
        let said = bare(&said);
        let near = match said {
            "hoje" => Some(0),
            "amanha" => Some(1),
            "depois de amanha" => Some(2),
            "ontem" => Some(-1),
            "anteontem" => Some(-2),
            _ => said.strip_prefix("daqui a ").and_then(|s| number(s.strip_suffix(" dias")?)).map(i64::from),
        };
        if let Some(days) = near {
            return Some(Day(today.0 + days));
        }
        if let Some(i) = WEEK.iter().map(|w| plain(w)).position(|w| said == w || Some(said) == w.strip_suffix(" feira")) {
            let ahead = (i as i64 - today.of_week() as i64).rem_euclid(7);
            return Some(Day(today.0 + if ahead == 0 { 7 } else { ahead }));
        }
        let (year, month, _) = today.date();
        // eight years, for the 29th of February
        if let Some(day) = (year..=year + 8).filter_map(|y| Day::in_year(said, y)).find(|day| *day >= today) {
            return Some(day);
        }
        match numbers(said)?[..] {
            // "2026-12-25"
            [y, m, d] if y > 31 => Day::new(y, m, d),
            [d, m, y] => Day::new(if y < 100 { 2000 + y } else { y }, m, d),
            [d] => (0..12)
                .filter_map(|i| Day::new(year + (month - 1 + i) / 12, (month - 1 + i) % 12 + 1, d))
                .find(|day| *day >= today),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_calendar() {
        assert_eq!(Day::new(1970, 1, 1), Some(Day(0)));
        assert_eq!(Day::new(2026, 12, 25).unwrap().week(), "sexta-feira");
        assert_eq!(Day::new(2000, 2, 29).unwrap().week(), "terça-feira");
        for wrong in [(2027, 2, 29), (2026, 4, 31), (2026, 13, 1), (2026, 0, 1), (2026, 1, 0), (1900, 2, 29)] {
            assert_eq!(Day::new(wrong.0, wrong.1, wrong.2), None, "{wrong:?}");
        }
        for n in (-200_000..200_000).step_by(37) {
            let (y, m, d) = Day(n).date();
            assert_eq!(Day::new(y, m, d), Some(Day(n)));
        }
        // today is what Windows says it is
        assert_eq!(Day::today().of_week(), local_time().wDayOfWeek as usize);
    }

    #[test]
    fn as_people_say_them() {
        let today = Day::new(2026, 12, 25).unwrap(); // a Friday
        for (said, day) in [
            ("hoje", (2026, 12, 25)),
            ("Amanhã", (2026, 12, 26)),
            ("depois de amanhã", (2026, 12, 27)),
            ("ontem", (2026, 12, 24)),
            ("daqui a dez dias", (2027, 1, 4)),
            ("terça", (2026, 12, 29)),
            ("na próxima terça-feira", (2026, 12, 29)),
            ("sábado que vem", (2026, 12, 26)),
            ("sexta", (2027, 1, 1)),
            ("dia 3", (2027, 1, 3)),
            ("dia 31", (2026, 12, 31)),
            ("25 de dezembro", (2026, 12, 25)),
            ("24 de dezembro", (2027, 12, 24)),
            ("primeiro de março", (2027, 3, 1)),
            ("7/9", (2027, 9, 7)),
            ("29 de fevereiro", (2028, 2, 29)),
            ("7 de setembro de 1822", (1822, 9, 7)),
            ("25/12/26", (2026, 12, 25)),
            ("2027-01-02", (2027, 1, 2)),
            ("Natal", (2026, 12, 25)),
            ("o ano novo", (2027, 1, 1)),
            ("Carnaval", (2027, 2, 9)),
            ("a Páscoa", (2027, 3, 28)),
            ("dia das mães", (2027, 5, 9)),
            ("no próximo dia dos pais", (2027, 8, 8)),
        ] {
            assert_eq!(Day::read(said, today).map(Day::date), Some(day), "{said}");
        }
        for other in ["", "meu aniversário", "dia 40", "31 de abril", "30 de fevereiro", "de", "1 2 3 4"] {
            assert_eq!(Day::read(other, today), None, "{other}");
        }
        for (said, day) in [("7 de setembro", (2026, 9, 7)), ("natal", (2025, 12, 25)), ("29 de fevereiro", (2024, 2, 29))] {
            assert_eq!(Day::last(said, today).map(Day::date), Some(day), "{said}");
        }
        assert_eq!([Day::last("amanhã", today), Day::last("terça", today), Day::last("7/9/2020", today)], [None; 3]);
        for easter in [(2000, 4, 23), (2024, 3, 31), (2025, 4, 20), (2026, 4, 5), (2038, 4, 25)] {
            assert_eq!(Day::easter(easter.0).unwrap().date(), easter);
        }
        assert_eq!(Day::new(2027, 3, 1).unwrap().text(), "1º de março de 2027");
    }
}
