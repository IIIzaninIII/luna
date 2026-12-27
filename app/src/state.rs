//! What the window edits: the settings and the names, and their files.

use std::path::PathBuf;

use luna_common::files::decode;
use luna_common::settings::{self, Kind};
use serde_json::{Map, Value};

pub struct State {
    folder: PathBuf,
    /// Every setting, and whatever else is in the file, which stays there.
    pub values: Map<String, Value>,
    pub names: String,
    /// False for a file in another encoding: saving it again would spoil the names.
    pub names_readable: bool,
    /// The folders in models/, but for the one of the language models.
    pub models: Vec<String>,
    /// settings.json cannot be read: these are the defaults, and saving puts them in its place.
    pub broken: bool,
    saved: (Map<String, Value>, String),
}

fn defaults() -> Map<String, Value> {
    settings::all().map(|(key, kind)| (key.to_string(), kind.default())).collect()
}

impl State {
    /// What is in the files, and what is wrong with them.
    pub fn open(folder: PathBuf) -> (State, Vec<String>) {
        let mut problems = Vec::new();
        let (mut values, mut broken) = (defaults(), false);
        match settings::read(&folder.join("settings.json")) {
            Ok(map) => values.extend(map.unwrap_or_default()),
            Err(e) => (broken, _) = (true, problems.push(e)),
        }
        let file = folder.join("names.txt");
        let (mut names, mut names_readable) = (String::new(), true);
        match std::fs::read(&file) {
            Ok(bytes) => names = decode(&bytes).trim_start_matches('\u{feff}').trim_end().replace("\r\n", "\n"),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => (names_readable, _) = (false, problems.push(format!("read {}: {e}", file.display()))),
        }
        if names.contains('\u{fffd}') {
            names_readable = false;
            problems.push(format!("{}: not in UTF-8", file.display()));
        }
        let entries = std::fs::read_dir(folder.join("models")).into_iter().flatten().flatten();
        let models = entries.filter(|e| e.path().is_dir()).map(|e| e.file_name().to_string_lossy().into_owned()).filter(|n| n != "llm").collect();
        let saved = (values.clone(), names.clone());
        (State { folder, values, names, names_readable, models, broken, saved }, problems)
    }

    pub fn flag(&self, key: &str) -> bool {
        self.values[key].as_bool().unwrap_or_default()
    }

    pub fn text(&self, key: &str) -> &str {
        self.values[key].as_str().unwrap_or_default()
    }

    pub fn saved(&self) -> &Map<String, Value> {
        &self.saved.0
    }

    /// As in the file: what the engine reads, and not what is being changed.
    pub fn saved_flag(&self, key: &str) -> bool {
        self.saved.0[key].as_bool().unwrap_or_default()
    }

    pub fn saved_text(&self, key: &str) -> &str {
        self.saved.0[key].as_str().unwrap_or_default()
    }

    /// As in the file.
    pub fn saved_number(&self, key: &str) -> f64 {
        self.saved.0[key].as_f64().unwrap_or_default()
    }

    /// Only this one: the other changes go on waiting to be saved.
    pub fn save_one(&mut self, key: &str, value: Value) -> Result<(), String> {
        let mut map = self.saved.0.clone();
        map.insert(key.into(), value.clone());
        self.write(&map)?;
        self.values.insert(key.into(), value);
        (self.saved.0, self.broken) = (map, false);
        Ok(())
    }

    /// Only what is not the default goes to the file, so a better default in a new version is used.
    fn write(&self, values: &Map<String, Value>) -> Result<(), String> {
        let is_default = |k: &str, v: &Value| settings::all().any(|(key, kind)| *key == k && kind.default() == *v);
        let map: Map<String, Value> =
            values.iter().filter(|(k, v)| !is_default(k, v)).map(|(k, v)| (k.clone(), v.clone())).collect();
        let text = serde_json::to_string_pretty(&map).map_err(|e| e.to_string())?;
        settings::write(&self.folder.join("settings.json"), &(text + "\n"))
    }

    /// The settings, but not the names, which have no default, nor those of the memory, which has its own tab.
    pub fn restore(&mut self) {
        self.values.extend(defaults().into_iter().filter(|(key, _)| !key.starts_with("memory")));
    }

    pub fn changed(&self) -> bool {
        self.values != self.saved.0 || self.names != self.saved.1
    }

    pub fn valid(&self) -> bool {
        settings::all().all(|(key, kind)| match kind {
            Kind::List(_) => settings::is_list(self.text(key)),
            _ => *key != "out" || !self.text(key).trim().is_empty(),
        })
    }

    pub fn save(&mut self) -> Result<(), String> {
        if self.values != self.saved.0 || self.broken {
            self.write(&self.values)?;
            (self.saved.0, self.broken) = (self.values.clone(), false);
        }
        if self.names != self.saved.1 {
            settings::write(&self.folder.join("names.txt"), &(self.names.trim_end().to_string() + "\n"))?;
            self.saved.1 = self.names.clone();
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn folder(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("luna_state_{name}_{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn saves_only_what_changed() {
        let d = folder("save");
        let (mut s, problems) = State::open(d.clone());
        assert!(problems.is_empty() && !s.changed() && s.valid());
        s.save().unwrap();
        assert!(!d.join("settings.json").exists() && !d.join("names.txt").exists());

        std::fs::write(d.join("settings.json"), "{\"keep\": 9, \"later\": 1}").unwrap();
        std::fs::write(d.join("names.txt"), "# artists\r\nDjavan\r\n").unwrap();
        let (mut s, _) = State::open(d.clone());
        s.values.insert("mic".into(), "A50".into());
        s.save().unwrap();
        assert_eq!(settings::read(&d.join("settings.json")).unwrap().unwrap(), {
            serde_json::from_str("{\"keep\": 9, \"later\": 1, \"mic\": \"A50\"}").unwrap()
        });
        s.restore();
        s.names += "\nÉrica";
        assert!(s.changed());
        s.save().unwrap();
        assert!(!s.changed());
        let (s, _) = State::open(d.clone());
        assert_eq!((s.names.as_str(), s.text("mic"), &s.values["later"]), ("# artists\nDjavan\nÉrica", "", &1.into()));
        // a downloaded model does not save what was being changed
        let (mut s, _) = State::open(d.clone());
        s.values.insert("keep".into(), 7.into());
        s.save_one("stt-model", "cohere-nano-int8".into()).unwrap();
        s.save_one("memory-health", "never".into()).unwrap();
        s.restore();
        assert_eq!(s.text("memory-health"), "never");
        s.values.insert("keep".into(), 7.into());
        s.values.insert("stt-model".into(), "cohere-nano-int8".into());
        assert!(s.changed() && s.saved_text("stt-model") == "cohere-nano-int8" && s.text("stt-model") == "cohere-nano-int8");
        assert!(settings::read(&d.join("settings.json")).unwrap().unwrap().get("keep").is_none());
        std::fs::remove_dir_all(d).unwrap();
    }

    #[test]
    fn files_with_problems_are_told_and_not_spoiled() {
        let d = folder("wrong");
        std::fs::write(d.join("settings.json"), "{\"keep\": \"many\"}").unwrap();
        std::fs::write(d.join("names.txt"), b"\xc9rica").unwrap();
        let (mut s, problems) = State::open(d.clone());
        assert!(problems.len() == 2 && !s.names_readable && !s.changed());
        s.save().unwrap();
        assert_eq!(settings::read(&d.join("settings.json")), Ok(Some(Map::new())));
        assert_eq!(std::fs::read(d.join("names.txt")).unwrap(), b"\xc9rica");
        s.values.insert("reask-ms".into(), "5,".into());
        assert!(!s.valid());
        std::fs::remove_dir_all(d).unwrap();
    }
}
