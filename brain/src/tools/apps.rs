//! The programs of the Start menu, by the names that people give them, and the windows they have open.

use std::path::Path;

use crate::shortcut::plain;

#[derive(Clone, Debug, Default, PartialEq)]
pub struct App {
    pub name: String,
    /// Its AppUserModelID, its file or an address: what Windows opens it by.
    pub id: String,
    /// Its file, when Windows says which it is.
    pub file: String,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Window {
    pub handle: isize,
    pub title: String,
    pub file: String,
    pub id: String,
}

/// A program that has a sound open.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Sound {
    pub pid: u32,
    pub file: String,
    pub id: String,
    pub volume: u32,
}

/// Whatever it is that opens pages.
pub const BROWSER: &str = "Navegador";
/// The model reads the names before anything is said: about 1400 tokens, of the 8 thousand that it has for everything.
const ROOM: usize = 4_500;

/// The manuals, the pages and the uninstallers that come with programs.
fn is_program(app: &App) -> bool {
    const NOT: [&str; 25] = [
        "uninstall",
        "uninstaller",
        "desinstalar",
        "desinstalador",
        "desinstaller",
        "readme",
        "license",
        "licenca",
        "eula",
        "changelog",
        "documentation",
        "documentacao",
        "manual",
        "manuals",
        "website",
        "faq",
        "faqs",
        "release notes",
        "user guide",
        "read me",
        "whatsnew",
        "samples",
        "sample",
        "web site",
        "reference",
    ];
    const FILES: [&str; 9] = ["txt", "htm", "html", "pdf", "chm", "url", "rtf", "md", "log"];
    let name = format!(" {} ", plain(&app.name));
    let page = |what: &str| {
        let what = what.to_lowercase();
        what.starts_with("http:") || what.starts_with("https:") || FILES.iter().any(|f| what.ends_with(&format!(".{f}")))
    };
    let about = NOT.iter().any(|n| name.contains(&format!(" {n} ")));
    !name.trim().is_empty() && !page(&app.id) && !page(&app.file) && !Path::new(&app.id).is_dir() && !about
}

/// The programs, with the names as they are said.
pub fn choose(all: Vec<App>, browser: String) -> Vec<App> {
    let clean = |a: App| App {
        name: a.name.replace(['®', '™', '©', '"'], "").split_whitespace().collect::<Vec<_>>().join(" "),
        ..a
    };
    let mut out: Vec<App> = all.into_iter().filter(is_program).map(clean).collect();
    if !browser.is_empty() {
        out.push(App { name: BROWSER.into(), id: browser.clone(), file: browser });
    }
    out.push(App { name: "YouTube".into(), id: "https://www.youtube.com/".into(), file: String::new() });
    // of two with the same name, the one of the Start menu
    let mut seen = std::collections::HashSet::new();
    out.retain(|a| seen.insert(plain(&a.name)));
    out.sort_by_key(|a| plain(&a.name));
    out
}

/// Those that the model knows. With too many, not the ones with long names, which are the least said: "abre" and the name
/// need no model.
pub fn told(apps: &[App]) -> Vec<&str> {
    let mut sizes: Vec<usize> = apps.iter().map(|a| a.name.len()).collect();
    sizes.sort();
    // 4: how each is written in the list
    let fit = sizes
        .iter()
        .scan(0, |total, n| {
            *total += n + 4;
            Some(*total)
        })
        .take_while(|total| *total <= ROOM)
        .count();
    let most = sizes.get(fit).copied().unwrap_or(usize::MAX);
    apps.iter().map(|a| a.name.as_str()).filter(|n| n.len() < most).collect()
}

/// The only one it can be: its name, or the words of it that people say, as "chrome" for "Google Chrome".
pub fn pick<'a>(names: impl Iterator<Item = &'a str>, said: &str) -> Option<usize> {
    let said = plain(said);
    if said.is_empty() {
        return None;
    }
    let names: Vec<String> = names.map(plain).collect();
    if let Some(i) = names.iter().position(|n| *n == said) {
        return Some(i);
    }
    let with = |n: &String| format!(" {n} ").contains(&format!(" {said} "));
    let mut found: Vec<usize> = (0..names.len()).filter(|i| with(&names[*i])).collect();
    found.sort_by_key(|i| names[*i].len());
    let first = *found.first()?;
    // "studio", when the others are "studio safe mode" and "studio reset"
    found.iter().all(|i| names[*i].starts_with(&names[first])).then_some(first)
}

fn stem(file: &str) -> String {
    Path::new(file).file_stem().map(|s| plain(&s.to_string_lossy())).unwrap_or_default()
}

impl Window {
    pub fn is_of(&self, app: &App) -> bool {
        let same = |a: &str, b: &str| !a.is_empty() && a.eq_ignore_ascii_case(b);
        same(&self.id, &app.id) || same(&self.file, &app.file) || same(&self.file, &app.id)
    }

    /// What to call it, to who has it open.
    fn name(&self, apps: &[App]) -> String {
        let app = apps.iter().find(|a| a.name != BROWSER && self.is_of(a));
        // most titles are "document - program"
        let title = || self.title.rsplit(" - ").next().unwrap_or_default().trim().to_string();
        app.map(|a| a.name.clone()).unwrap_or_else(title)
    }
}

/// The names of the programs that are open, each of them once.
pub fn open_now(windows: &[Window], apps: &[App]) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for name in windows.iter().map(|w| w.name(apps)) {
        if !out.contains(&name) {
            out.push(name);
        }
    }
    out
}

/// The windows of the program that was said, and its name.
pub fn windows_of(said: &str, windows: &[Window], apps: &[App]) -> Option<(String, Vec<Window>)> {
    let of = |keep: &dyn Fn(&Window) -> bool| windows.iter().filter(|w| keep(w)).cloned().collect::<Vec<_>>();
    if let Some(i) = pick(apps.iter().map(|a| a.name.as_str()), said) {
        let found = of(&|w| w.is_of(&apps[i]));
        if let Some(one) = found.first() {
            return Some((one.name(apps), found));
        }
    }
    // the Start menu may have another file than the one that has the window
    let open = open_now(windows, apps);
    if let Some(i) = pick(open.iter().map(String::as_str), said) {
        return Some((open[i].clone(), of(&|w| w.name(apps) == open[i])));
    }
    let word = plain(said).replace(' ', "");
    let found = of(&|w| word.len() > 2 && stem(&w.file).replace(' ', "") == word);
    found.first().map(|w| (w.name(apps), found.clone()))
}

/// The sounds of the program that was said, and its name.
pub fn sounds_of(said: &str, sounds: &[Sound], windows: &[Window], apps: &[App]) -> Option<(String, Vec<Sound>)> {
    let of = |keep: &dyn Fn(&Sound) -> bool| sounds.iter().filter(|s| keep(s)).cloned().collect::<Vec<_>>();
    let joined = |text: &str| plain(text).replace(' ', "");
    let named = |s: &Sound, name: &str| !name.is_empty() && joined(&stem(&s.file)) == name;
    if let Some(i) = pick(apps.iter().map(|a| a.name.as_str()), said) {
        let app = &apps[i];
        let found = of(&|s| {
            let window = Window { file: s.file.clone(), id: s.id.clone(), ..Default::default() };
            window.is_of(app) || named(s, &joined(&app.name)) || is_part(&s.file, &app.file)
        });
        if !found.is_empty() {
            return Some((app.name.clone(), found));
        }
    }
    // a game is often not in the Start menu, but its window has its name
    if let Some((name, open)) = windows_of(said, windows, apps) {
        let same = |a: &str, b: &str| !a.is_empty() && a.eq_ignore_ascii_case(b);
        let found = of(&|s| open.iter().any(|w| same(&w.file, &s.file) || same(&w.id, &s.id)));
        if !found.is_empty() {
            return Some((name, found));
        }
    }
    let found = of(&|s| named(s, &joined(said)));
    (!found.is_empty()).then(|| (said.trim().into(), found))
}

/// "steamwebhelper.exe", which has the sound of "steam.exe" and is in a folder of its own. Not a game that is in there too.
fn is_part(file: &str, of: &str) -> bool {
    let (Some(folder), root) = (Path::new(of).parent(), stem(of)) else { return false };
    let folder = folder.to_string_lossy().to_lowercase();
    root.len() > 3 && !folder.is_empty() && file.to_lowercase().starts_with(&format!("{folder}\\")) && stem(file).starts_with(&root)
}

/// "a Calculadora", "as Configurações", "o Word".
pub fn with_article(name: &str) -> String {
    const HERS: [&str; 12] = [
        "calculadora",
        "camera",
        "lupa",
        "ferramenta",
        "limpeza",
        "conexao",
        "configuracao",
        "seguranca",
        "politica",
        "pagina",
        "unidade",
        "loja",
    ];
    const THEIRS: [(&str, &str); 7] = [
        ("configuracoes", "as"),
        ("fotos", "as"),
        ("ferramentas", "as"),
        ("informacoes", "as"),
        ("legendas", "as"),
        ("servicos", "os"),
        ("mapas", "os"),
    ];
    let first = plain(name).split(' ').next().unwrap_or_default().to_string();
    let theirs = THEIRS.iter().find(|t| t.0 == first).map(|t| t.1);
    format!("{} {name}", theirs.unwrap_or(if HERS.contains(&first.as_str()) { "a" } else { "o" }))
}

/// "o Word, o Excel e a Calculadora".
pub fn together(names: &[String]) -> String {
    let names: Vec<String> = names.iter().map(|n| with_article(n)).collect();
    match &names[..] {
        [] => String::new(),
        [one] => one.clone(),
        [before @ .., last] => format!("{} e {last}", before.join(", ")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn app(name: &str, id: &str, file: &str) -> App {
        App { name: name.into(), id: id.into(), file: file.into() }
    }

    fn window(handle: isize, title: &str, file: &str, id: &str) -> Window {
        Window { handle, title: title.into(), file: file.into(), id: id.into() }
    }

    fn apps() -> Vec<App> {
        choose(
            vec![
                app("Word", "Microsoft.Office.WINWORD.EXE.15", "C:\\Office\\WINWORD.EXE"),
                app("Google Chrome", "Chrome", "C:\\Chrome\\chrome.exe"),
                app("Calculadora", "Microsoft.WindowsCalculator!App", ""),
                app("Night Fishing™ II", "steam://rungameid/1", ""),
                app("Studio (x64)", "{1}\\studio.exe", "C:\\Studio\\studio.exe"),
                app("Studio (x64) (reset)", "Microsoft.AutoGenerated.{2}", "C:\\Studio\\studio.exe"),
                app("Python 3.8", "p8", ""),
                app("Python 3.9", "p9", ""),
                app("Studio Manual", "{1}\\help.exe", ""),
                app("Uninstall Studio", "{1}\\unins000.exe", ""),
                app("Notes of Studio", "{1}\\notes.txt", ""),
                app("Studio on the Web", "https://example.com/", ""),
                app("Word", "another", ""),
            ],
            "C:\\Chrome\\chrome.exe".into(),
        )
    }

    #[test]
    fn what_is_in_the_menu() {
        let names: Vec<String> = apps().into_iter().map(|a| a.name).collect();
        assert_eq!(
            names,
            [
                "Calculadora",
                "Google Chrome",
                "Navegador",
                "Night Fishing II",
                "Python 3.8",
                "Python 3.9",
                "Studio (x64)",
                "Studio (x64) (reset)",
                "Word",
                "YouTube"
            ]
        );
        assert_eq!(told(&apps()).len(), names.len());
        let many = (0..500).map(|i| app(&format!("Programa {i:03}{}", "x".repeat(i % 9)), "x", "")).collect();
        let many = choose(many, String::new());
        let told = told(&many);
        assert!(many.len() == 501 && (200..300).contains(&told.len()) && told.contains(&"YouTube"), "{}", told.len());
    }

    #[test]
    fn by_the_name_that_people_say() {
        let apps = apps();
        for (said, name) in [
            ("chrome", Some("Google Chrome")),
            ("Calculadora.", Some("Calculadora")),
            ("night fishing", Some("Night Fishing II")),
            ("studio", Some("Studio (x64)")),
            ("navegador", Some("Navegador")),
            ("python", None),
            ("office", None),
            ("", None),
        ] {
            let found = pick(apps.iter().map(|a| a.name.as_str()), said).map(|i| apps[i].name.as_str());
            assert_eq!(found, name, "{said}");
        }
    }

    #[test]
    fn the_windows_of_each() {
        let apps = apps();
        let windows = [
            window(1, "Carta - Word", "c:\\office\\winword.exe", ""),
            window(2, "Notícias - Google Chrome", "C:\\Chrome\\chrome.exe", "Chrome"),
            window(3, "E-mail - Google Chrome", "C:\\Chrome\\chrome.exe", "Chrome"),
            window(4, "Calculadora", "C:\\Windows\\ApplicationFrameHost.exe", "Microsoft.WindowsCalculator!App"),
            window(5, "geral - Chat", "C:\\Chat\\app-1.0\\chat.exe", "com.chat"),
        ];
        assert_eq!(open_now(&windows, &apps), ["Word", "Google Chrome", "Calculadora", "Chat"]);
        let of =
            |said: &str| windows_of(said, &windows, &apps).map(|(n, w)| (n, w.iter().map(|w| w.handle).collect::<Vec<_>>()));
        assert_eq!(of("Word"), Some(("Word".into(), vec![1])));
        assert_eq!(of("navegador"), Some(("Google Chrome".into(), vec![2, 3])));
        assert_eq!(of("chrome"), Some(("Google Chrome".into(), vec![2, 3])));
        assert_eq!(of("calculadora"), Some(("Calculadora".into(), vec![4])));
        assert_eq!(of("chat"), Some(("Chat".into(), vec![5])));
        assert_eq!([of("Python 3.8"), of("Excel"), of("")], [None, None, None]);
        assert_eq!(
            together(&["Word".into(), "Calculadora".into(), "Configurações".into()]),
            "o Word, a Calculadora e as Configurações"
        );
    }
}
