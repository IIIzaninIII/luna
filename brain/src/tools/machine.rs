//! What Luna does to this computer. The tests have another one, which does nothing and writes down what it was asked.

use std::collections::HashMap;
use std::ffi::c_void;
use std::path::{Path, PathBuf};
use std::ptr::null;
use std::time::{Duration, Instant};

use luna_common::vault::{self, Access};
use luna_common::{note, process};
use windows::Win32::System::Com::{
    CLSCTX_LOCAL_SERVER, COINIT_MULTITHREADED, CoCreateInstance, CoInitializeEx, CoTaskMemFree, IDispatch, IServiceProvider,
};
use windows::Win32::System::Variant::VARIANT;
use windows::Win32::UI::Shell::PropertiesSystem::{IPropertyStore, PSGetPropertyKeyFromName, SHGetPropertyStoreForWindow};
use windows::Win32::UI::Shell::{
    BHID_EnumItems, FOLDERID_AppsFolder, IEnumShellItems, IShellBrowser, IShellDispatch2, IShellFolderViewDual, IShellItem,
    IShellItem2, IShellWindows, KF_FLAG_DEFAULT, SHGetKnownFolderItem, SID_STopLevelBrowser, SIGDN, SIGDN_NORMALDISPLAY,
    SIGDN_PARENTRELATIVEPARSING, SVGIO_BACKGROUND, SWC_DESKTOP, SWFO_NEEDDISPATCH, ShellWindows,
};
use windows::core::{BSTR, Interface, PWSTR, w};
use windows_sys::Win32::Foundation::{
    CloseHandle, ERROR_SUCCESS, GetLastError, HWND, INVALID_HANDLE_VALUE, LPARAM, WAIT_OBJECT_0,
};
use windows_sys::Win32::Graphics::Dwm::{DWMWA_CLOAKED, DwmGetWindowAttribute};
use windows_sys::Win32::Media::Audio::{PlaySoundW, SND_ASYNC, SND_FILENAME, SND_LOOP, SND_NODEFAULT};
use windows_sys::Win32::Security::{
    AdjustTokenPrivileges, LUID_AND_ATTRIBUTES, LookupPrivilegeValueW, SE_PRIVILEGE_ENABLED, SE_SHUTDOWN_NAME,
    TOKEN_ADJUST_PRIVILEGES, TOKEN_DUPLICATE, TOKEN_PRIVILEGES, TOKEN_QUERY,
};
use windows_sys::Win32::Storage::Packaging::Appx::GetApplicationUserModelId;
use windows_sys::Win32::System::Diagnostics::ToolHelp::{
    CreateToolhelp32Snapshot, PROCESSENTRY32W, Process32FirstW, Process32NextW, TH32CS_SNAPPROCESS,
};
use windows_sys::Win32::System::Environment::{CreateEnvironmentBlock, DestroyEnvironmentBlock};
use windows_sys::Win32::System::Power::SetSuspendState;
use windows_sys::Win32::System::Shutdown::{EWX_POWEROFF, EWX_REBOOT, ExitWindowsEx, SHTDN_REASON_FLAG_PLANNED};
use windows_sys::Win32::System::Threading::{
    CREATE_NO_WINDOW, CREATE_UNICODE_ENVIRONMENT, CreateProcessW, EXTENDED_STARTUPINFO_PRESENT, GetCurrentProcess,
    GetExitCodeProcess, InitializeProcThreadAttributeList, LPPROC_THREAD_ATTRIBUTE_LIST, OpenProcess, OpenProcessToken,
    PROC_THREAD_ATTRIBUTE_PARENT_PROCESS, PROCESS_CREATE_PROCESS, PROCESS_INFORMATION, PROCESS_QUERY_LIMITED_INFORMATION,
    QueryFullProcessImageNameW, STARTUPINFOEXW, UpdateProcThreadAttribute, WaitForSingleObject,
};
use windows_sys::Win32::UI::Input::KeyboardAndMouse::{INPUT, INPUT_MOUSE, SendInput};
use windows_sys::Win32::UI::Shell::{
    ASSOCF_NONE, ASSOCSTR_EXECUTABLE, AssocQueryStringW, NIF_ICON, NIF_INFO, NIF_TIP, NIIF_INFO, NIIF_NOSOUND, NIM_ADD,
    NIM_DELETE, NIM_MODIFY, NOTIFYICONDATAW, SEE_MASK_FLAG_NO_UI, SEE_MASK_NOASYNC, SHELLEXECUTEINFOW, Shell_NotifyIconW,
    ShellExecuteExW,
};
use windows_sys::Win32::UI::WindowsAndMessaging::{
    CreateWindowExW, DestroyWindow, DispatchMessageW, EnumWindows, FindWindowW, GW_OWNER, GWL_EXSTYLE, GetClassNameW,
    GetForegroundWindow, GetShellWindow, GetWindow, GetWindowLongW, GetWindowTextW, GetWindowThreadProcessId, HWND_MESSAGE,
    IDI_INFORMATION, IsIconic, IsWindowVisible, LoadIconW, PM_REMOVE, PeekMessageW, PostMessageW, SW_RESTORE,
    SW_SHOWMINNOACTIVE, SW_SHOWNORMAL, SetForegroundWindow, ShowWindow, WM_CLOSE, WS_EX_TOOLWINDOW,
};

use super::apps::{App, Sound, Window};
use super::confirm::{Power, Yes};
use super::media::{self, Key, Player};
use super::notice;
use super::volume::{self, Change};
use crate::web::{self, Answer, Ask};

/// How long the window of a program may take to appear.
const OPENS: Duration = Duration::from_secs(10);
/// With no new window until then, it was already open.
const THERE: Duration = Duration::from_secs(2);
/// For the window of a program to stay in front.
const SETTLES: Duration = Duration::from_secs(2);
/// In milliseconds, for Windows to say whether it opened.
const OPENED: u32 = 5_000;
/// How long a program has to close, before it is said that it did not.
const CLOSES: Duration = Duration::from_secs(3);
/// A notification goes away with its icon, by the clock.
const SHOWN: Duration = Duration::from_secs(30);

pub trait Machine: Send + Sync {
    fn volume(&self, action: &str, percent: Option<u64>) -> Result<String, String>;
    /// The programs that have a sound open.
    fn sounds(&self) -> Result<Vec<Sound>, String>;
    fn mix(&self, sounds: &[Sound], change: Change) -> Result<(), String>;
    /// All that is in the Start menu.
    fn apps(&self) -> Result<Vec<App>, String>;
    /// `front`: it was what was asked for, and not only what has to be open for it.
    fn open(&self, app: &App, front: bool) -> Result<(), String>;
    /// The file of the program that opens a page.
    fn browser(&self) -> String;
    /// The windows of programs, but for those of Luna.
    fn windows(&self) -> Vec<Window>;
    /// Asks them to close, as their own button does, and says how many did: a program may ask whether to save.
    fn close(&self, windows: &[Window], yes: &Yes) -> usize;
    fn power(&self, how: Power, yes: &Yes) -> Result<(), String>;
    fn notify(&self, text: &str);
    /// The sound of an alarm, until it is told to stop.
    fn ring(&self, on: bool);
    /// The programs that play something, the one that Windows would control first.
    fn players(&self) -> Result<Vec<Player>, String>;
    /// Whether the program took it.
    fn press(&self, player: &str, key: Key) -> Result<bool, String>;
    /// To the Spotify of the user.
    fn access(&self) -> Option<Access>;
    fn keep(&self, access: &Access) -> Result<(), String>;
    fn web(&self, ask: &Ask) -> Result<Answer, String>;
}

/// This computer.
pub struct Windows {
    /// For the tests, which are not to be heard.
    silent: bool,
}

impl Windows {
    pub fn new() -> Windows {
        Windows { silent: std::env::var_os("LUNA_SILENT").is_some() }
    }
}

fn wide(text: &str) -> Vec<u16> {
    text.encode_utf16().chain([0]).collect()
}

fn narrow(text: &[u16]) -> String {
    String::from_utf16_lossy(&text[..text.iter().position(|c| *c == 0).unwrap_or(text.len())])
}

pub fn com() -> windows::core::Result<()> {
    // already done in this thread is not an error
    unsafe { CoInitializeEx(None, COINIT_MULTITHREADED).ok() }
}

fn taken(text: PWSTR) -> String {
    unsafe {
        let out = text.to_string().unwrap_or_default();
        CoTaskMemFree(Some(text.0 as *const c_void));
        out
    }
}

fn menu() -> windows::core::Result<Vec<App>> {
    com()?;
    let mut out = Vec::new();
    unsafe {
        let mut target = Default::default();
        PSGetPropertyKeyFromName(w!("System.Link.TargetParsingPath"), &mut target)?;
        let folder: IShellItem = SHGetKnownFolderItem(&FOLDERID_AppsFolder, KF_FLAG_DEFAULT, None)?;
        let items: IEnumShellItems = folder.BindToHandler(None, &BHID_EnumItems)?;
        loop {
            let mut one = [None];
            if items.Next(&mut one, None).is_err() {
                break;
            }
            let [Some(item)] = one else { break };
            let name = |how: SIGDN| item.GetDisplayName(how).map(taken).unwrap_or_default();
            let file = item.cast::<IShellItem2>().and_then(|i| i.GetString(&target)).map(taken).unwrap_or_default();
            out.push(App { name: name(SIGDN_NORMALDISPLAY), id: name(SIGDN_PARENTRELATIVEPARSING), file });
        }
    }
    Ok(out)
}

/// Not from here: what this program opens ends with it, and has its environment.
/// `front`: or else behind what the user has there, if the program lets it.
pub fn explorer(what: &str, front: bool) -> Result<(), String> {
    let how = if front { SW_SHOWNORMAL } else { SW_SHOWMINNOACTIVE };
    match desktop() {
        Ok(shell) => {
            let none = VARIANT::default();
            unsafe { shell.ShellExecute(&BSTR::from(what), &none, &none, &none, &VARIANT::from(how)) }
                .map_err(|e| e.to_string())
        }
        // another program may be in the place of the Explorer
        Err(_) => by_the_shell(what, how as u16).map_err(|e| e.to_string()),
    }
}

/// What opens programs in the Explorer.
fn desktop() -> windows::core::Result<IShellDispatch2> {
    com()?;
    unsafe {
        let windows: IShellWindows = CoCreateInstance(&ShellWindows, None, CLSCTX_LOCAL_SERVER)?;
        let (none, mut window) = (VARIANT::default(), 0);
        let desktop: IDispatch = windows.FindWindowSW(&VARIANT::from(0), &none, SWC_DESKTOP, &mut window, SWFO_NEEDDISPATCH)?;
        let browser: IShellBrowser = desktop.cast::<IServiceProvider>()?.QueryService(&SID_STopLevelBrowser)?;
        let background: IDispatch = browser.QueryActiveShellView()?.GetItemObject(SVGIO_BACKGROUND)?;
        background.cast::<IShellFolderViewDual>()?.Application()?.cast()
    }
}

/// This program, which opens it and ends.
fn opener() -> PathBuf {
    let this = std::env::current_exe().unwrap_or_default();
    // that of the tests only runs tests: the program has to be built before
    if cfg!(test) { this.ancestors().nth(5).unwrap().join("luna_brain.exe") } else { this }
}

/// What `--open` does.
pub fn open_here(what: &str, front: bool) -> Result<(), String> {
    com().map_err(|e| e.to_string())?;
    let file = wide(what);
    let mut ask: SHELLEXECUTEINFOW = unsafe { std::mem::zeroed() };
    ask.cbSize = size_of::<SHELLEXECUTEINFOW>() as u32;
    (ask.fMask, ask.lpFile) = (SEE_MASK_NOASYNC | SEE_MASK_FLAG_NO_UI, file.as_ptr());
    ask.nShow = if front { SW_SHOWNORMAL } else { SW_SHOWMINNOACTIVE };
    if unsafe { ShellExecuteExW(&mut ask) } == 0 { Err(std::io::Error::last_os_error().to_string()) } else { Ok(()) }
}

/// As if the program that shows the desktop had opened it, whichever that is.
fn by_the_shell(what: &str, how: u16) -> std::io::Result<()> {
    if what.contains('"') {
        return Err(std::io::ErrorKind::InvalidInput.into());
    }
    let ok = |done: i32| if done == 0 { Err(std::io::Error::last_os_error()) } else { Ok(()) };
    let opener = opener();
    let show = if how == SW_SHOWNORMAL as u16 { "front" } else { "back" };
    let mut line = wide(&format!("\"{}\" --open \"{what}\" {show}", opener.display()));
    let opener = wide(&opener.display().to_string());
    unsafe {
        let mut pid = 0;
        GetWindowThreadProcessId(GetShellWindow(), &mut pid);
        let shell = OpenProcess(PROCESS_CREATE_PROCESS, 0, pid);
        if shell.is_null() {
            return Err(std::io::Error::last_os_error());
        }
        let (mut token, mut environment) = (std::ptr::null_mut(), std::ptr::null_mut());
        // room for one attribute, aligned
        let (mut list, mut size) = ([0usize; 16], size_of::<[usize; 16]>());
        let attributes = list.as_mut_ptr() as LPPROC_THREAD_ATTRIBUTE_LIST;
        let done = (|| {
            ok(OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY | TOKEN_DUPLICATE, &mut token))?;
            ok(CreateEnvironmentBlock(&mut environment, token, 0))?;
            ok(InitializeProcThreadAttributeList(attributes, 1, 0, &mut size))?;
            let parent = PROC_THREAD_ATTRIBUTE_PARENT_PROCESS as usize;
            let (value, n) = (&raw const shell as *const c_void, size_of_val(&shell));
            ok(UpdateProcThreadAttribute(attributes, 0, parent, value, n, std::ptr::null_mut(), null()))?;
            let mut start: STARTUPINFOEXW = std::mem::zeroed();
            start.StartupInfo.cb = size_of::<STARTUPINFOEXW>() as u32;
            start.lpAttributeList = attributes;
            let mut opened: PROCESS_INFORMATION = std::mem::zeroed();
            ok(CreateProcessW(
                opener.as_ptr(),
                line.as_mut_ptr(),
                null(),
                null(),
                0,
                EXTENDED_STARTUPINFO_PRESENT | CREATE_UNICODE_ENVIRONMENT | CREATE_NO_WINDOW,
                environment,
                null(),
                &start.StartupInfo,
                &mut opened,
            ))?;
            // one that takes longer is asking the user something
            let (ended, mut code) = (WaitForSingleObject(opened.hProcess, OPENED) == WAIT_OBJECT_0, 0);
            GetExitCodeProcess(opened.hProcess, &mut code);
            CloseHandle(opened.hThread);
            CloseHandle(opened.hProcess);
            if ended && code != 0 { Err(std::io::Error::other(format!("not opened: {what}"))) } else { Ok(()) }
        })();
        if !environment.is_null() {
            DestroyEnvironmentBlock(environment);
        }
        if !token.is_null() {
            CloseHandle(token);
        }
        CloseHandle(shell);
        done
    }
}

/// The windows of programs, the ones in front first.
fn programs() -> Vec<Window> {
    let mut list: Vec<HWND> = Vec::new();
    unsafe { EnumWindows(Some(each), &raw mut list as LPARAM) };
    let ours = std::env::current_exe().ok().and_then(|e| e.parent().map(|d| d.join("Luna.exe"))).unwrap_or_default();
    let one = |window: HWND| {
        let (mut pid, mut title) = (0, [0; 512]);
        unsafe {
            GetWindowThreadProcessId(window, &mut pid);
            GetWindowTextW(window, title.as_mut_ptr(), title.len() as i32);
        }
        let (file, id) = program(pid);
        // the window's own comes first: many programs of the Store are in the window of another
        let id = id_of(window).ok().filter(|i| !i.is_empty()).unwrap_or(id);
        Window { handle: window as isize, title: narrow(&title), file, id }
    };
    list.into_iter().map(one).filter(|w| !w.title.is_empty() && Path::new(&w.file) != ours).collect()
}

/// Windows only lets a window come to the front if who asks for it has just had some input: this one moves nothing.
fn to_front(window: HWND) {
    unsafe {
        if IsIconic(window) != 0 {
            ShowWindow(window, SW_RESTORE);
        }
        let mut nothing: INPUT = std::mem::zeroed();
        nothing.r#type = INPUT_MOUSE;
        SendInput(1, &nothing, size_of::<INPUT>() as i32);
        SetForegroundWindow(window);
    }
}

/// What was asked for by voice would open behind what the user has in front.
fn bring(app: &App, before: &[Window]) {
    let start = Instant::now();
    while start.elapsed() < OPENS {
        std::thread::sleep(Duration::from_millis(100));
        let now = programs();
        let new = now.iter().find(|w| !before.iter().any(|b| b.handle == w.handle));
        let there = now.iter().find(|w| w.is_of(app)).filter(|_| start.elapsed() > THERE);
        if let Some(w) = new.or(there) {
            // some do come by themselves, and what was in front may take its place back
            let (end, mut stays) = (Instant::now() + SETTLES, 0);
            while stays < 5 && Instant::now() < end {
                std::thread::sleep(Duration::from_millis(100));
                let there = unsafe { GetForegroundWindow() } == w.handle as HWND;
                stays = if there { stays + 1 } else { 0 };
                if !there && start.elapsed() > Duration::from_millis(300) {
                    to_front(w.handle as HWND);
                }
            }
            return;
        }
    }
}

/// The program of a process, and its AppUserModelID if it is one of the Store.
fn program(pid: u32) -> (String, String) {
    unsafe {
        let process = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid);
        if process.is_null() {
            return Default::default();
        }
        let (mut file, mut n) = ([0; 1024], 1024);
        let file =
            if QueryFullProcessImageNameW(process, 0, file.as_mut_ptr(), &mut n) != 0 { narrow(&file) } else { String::new() };
        let (mut id, mut n) = ([0; 256], 256);
        let id = if GetApplicationUserModelId(process, &mut n, id.as_mut_ptr()) == ERROR_SUCCESS {
            narrow(&id)
        } else {
            String::new()
        };
        CloseHandle(process);
        (file, id)
    }
}

/// Each process, and the one that opened it.
fn parents() -> HashMap<u32, u32> {
    let mut out = HashMap::new();
    unsafe {
        let all = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0);
        if all == INVALID_HANDLE_VALUE {
            return out;
        }
        let mut one: PROCESSENTRY32W = std::mem::zeroed();
        one.dwSize = size_of::<PROCESSENTRY32W>() as u32;
        let mut more = Process32FirstW(all, &mut one);
        while more != 0 {
            out.insert(one.th32ProcessID, one.th32ParentProcessID);
            more = Process32NextW(all, &mut one);
        }
        CloseHandle(all);
    }
    out
}

/// The program that a process is of. The ones made of pages play through the Edge that they have inside.
fn owner(mut pid: u32, parents: &HashMap<u32, u32>) -> (String, String) {
    const DEEP: usize = 5;
    let first = program(pid);
    let mut now = first.clone();
    for _ in 0..DEEP {
        if !now.0.to_lowercase().ends_with("\\msedgewebview2.exe") {
            return now;
        }
        let Some(up) = parents.get(&pid) else { break };
        pid = *up;
        now = program(pid);
    }
    first
}

/// The AppUserModelID that a window says it has.
fn id_of(window: HWND) -> windows::core::Result<String> {
    unsafe {
        let mut key = Default::default();
        PSGetPropertyKeyFromName(w!("System.AppUserModel.ID"), &mut key)?;
        let store: IPropertyStore = SHGetPropertyStoreForWindow(windows::Win32::Foundation::HWND(window))?;
        Ok(store.GetValue(&key)?.to_string())
    }
}

/// Whether the user sees it as the window of a program, as Alt+Tab does.
fn is_program(window: HWND) -> bool {
    // the desktop and the taskbar
    const WINDOWS: [&str; 5] = ["Progman", "WorkerW", "Shell_TrayWnd", "Shell_SecondaryTrayWnd", "Windows.UI.Core.CoreWindow"];
    unsafe {
        let (mut cloaked, mut class) = (0u32, [0; 64]);
        DwmGetWindowAttribute(window, DWMWA_CLOAKED as u32, (&raw mut cloaked).cast(), 4);
        GetClassNameW(window, class.as_mut_ptr(), class.len() as i32);
        IsWindowVisible(window) != 0
            && cloaked == 0
            && GetWindow(window, GW_OWNER).is_null()
            && GetWindowLongW(window, GWL_EXSTYLE) as u32 & WS_EX_TOOLWINDOW == 0
            && !WINDOWS.contains(&narrow(&class).as_str())
    }
}

unsafe extern "system" fn each(window: HWND, list: LPARAM) -> i32 {
    if is_program(window) {
        unsafe { (*(list as *mut Vec<HWND>)).push(window) };
    }
    1
}

fn may_shut_down() -> Result<(), String> {
    unsafe {
        let mut token = std::ptr::null_mut();
        if OpenProcessToken(GetCurrentProcess(), TOKEN_ADJUST_PRIVILEGES, &mut token) == 0 {
            return Err(format!("OpenProcessToken: {}", GetLastError()));
        }
        let mut one: LUID_AND_ATTRIBUTES = std::mem::zeroed();
        one.Attributes = SE_PRIVILEGE_ENABLED;
        LookupPrivilegeValueW(null(), SE_SHUTDOWN_NAME, &mut one.Luid);
        let all = TOKEN_PRIVILEGES { PrivilegeCount: 1, Privileges: [one] };
        AdjustTokenPrivileges(token, 0, &all, 0, std::ptr::null_mut(), std::ptr::null_mut());
        // it says that it went well when it did not
        let error = GetLastError();
        CloseHandle(token);
        if error == ERROR_SUCCESS { Ok(()) } else { Err(format!("SeShutdownPrivilege: {error}")) }
    }
}

/// Whether the taskbar is that of Windows, which is what shows its notifications.
fn has_explorer() -> bool {
    let mut pid = 0;
    unsafe { GetWindowThreadProcessId(FindWindowW(wide("Shell_TrayWnd").as_ptr(), null()), &mut pid) };
    Path::new(&program(pid).0).file_name().is_some_and(|n| n.eq_ignore_ascii_case("explorer.exe"))
}

/// A notification, for as long as this takes.
fn show(text: &str) {
    if !has_explorer() {
        return notice::show(text, SHOWN);
    }
    unsafe {
        let window = CreateWindowExW(
            0,
            wide("STATIC").as_ptr(),
            null(),
            0,
            0,
            0,
            0,
            0,
            HWND_MESSAGE,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            null(),
        );
        let mut icon: NOTIFYICONDATAW = std::mem::zeroed();
        (icon.cbSize, icon.hWnd, icon.uID) = (size_of::<NOTIFYICONDATAW>() as u32, window, 1);
        // the alarm has its own sound
        (icon.uFlags, icon.dwInfoFlags) = (NIF_ICON | NIF_TIP, NIIF_INFO | NIIF_NOSOUND);
        icon.hIcon = LoadIconW(std::ptr::null_mut(), IDI_INFORMATION);
        let fill = |to: &mut [u16], text: &str| {
            let text = text.encode_utf16().take(to.len() - 1);
            to.iter_mut().zip(text).for_each(|(to, c)| *to = c);
        };
        fill(&mut icon.szInfo, text);
        fill(&mut icon.szInfoTitle, "Luna");
        fill(&mut icon.szTip, "Luna");
        let there = Shell_NotifyIconW(NIM_ADD, &icon);
        icon.uFlags = NIF_INFO;
        if there == 0 || Shell_NotifyIconW(NIM_MODIFY, &icon) == 0 {
            note!("{} no notification: {}", process::now(), GetLastError());
        }
        let end = Instant::now() + SHOWN;
        while Instant::now() < end {
            let mut message = std::mem::zeroed();
            while PeekMessageW(&mut message, window, 0, 0, PM_REMOVE) != 0 {
                DispatchMessageW(&message);
            }
            std::thread::sleep(Duration::from_millis(200));
        }
        Shell_NotifyIconW(NIM_DELETE, &icon);
        DestroyWindow(window);
    }
}

impl Machine for Windows {
    fn volume(&self, action: &str, percent: Option<u64>) -> Result<String, String> {
        volume::change(action, percent)
    }

    fn sounds(&self) -> Result<Vec<Sound>, String> {
        let parents = parents();
        let one = |(pid, volume)| {
            let (file, id) = owner(pid, &parents);
            Sound { pid, file, id, volume }
        };
        Ok(volume::mixer()?.into_iter().map(one).collect())
    }

    fn mix(&self, sounds: &[Sound], change: Change) -> Result<(), String> {
        volume::mix(&sounds.iter().map(|s| s.pid).collect::<Vec<_>>(), change)
    }

    fn apps(&self) -> Result<Vec<App>, String> {
        menu().map_err(|e| format!("the Start menu: {e}"))
    }

    fn open(&self, app: &App, front: bool) -> Result<(), String> {
        // an address and the file of a program are opened as they are
        let plain = app.id.contains("://") || app.id == app.file;
        let what = if plain { app.id.clone() } else { format!("shell:AppsFolder\\{}", app.id) };
        let (app, before) = (app.clone(), programs());
        explorer(&what, front)?;
        if front {
            std::thread::spawn(move || bring(&app, &before));
        }
        Ok(())
    }

    fn browser(&self) -> String {
        let (mut file, mut n) = ([0; 1024], 1024);
        let done = unsafe {
            AssocQueryStringW(
                ASSOCF_NONE,
                ASSOCSTR_EXECUTABLE,
                wide("https").as_ptr(),
                wide("open").as_ptr(),
                file.as_mut_ptr(),
                &mut n,
            )
        };
        if done == 0 { narrow(&file) } else { String::new() }
    }

    fn windows(&self) -> Vec<Window> {
        programs()
    }

    fn close(&self, windows: &[Window], _: &Yes) -> usize {
        for w in windows {
            unsafe { PostMessageW(w.handle as HWND, WM_CLOSE, 0, 0) };
        }
        let end = Instant::now() + CLOSES;
        loop {
            // some of them only hide, which is the same to who sees it
            let closed = windows.iter().filter(|w| unsafe { IsWindowVisible(w.handle as HWND) } == 0).count();
            if closed == windows.len() || Instant::now() > end {
                return closed;
            }
            std::thread::sleep(Duration::from_millis(100));
        }
    }

    /// Never by force: a program that has something to save still asks.
    fn power(&self, how: Power, _: &Yes) -> Result<(), String> {
        may_shut_down()?;
        let done = match how {
            Power::Off => unsafe { ExitWindowsEx(EWX_POWEROFF, SHTDN_REASON_FLAG_PLANNED) != 0 },
            Power::Restart => unsafe { ExitWindowsEx(EWX_REBOOT, SHTDN_REASON_FLAG_PLANNED) != 0 },
            Power::Sleep => {
                // it only comes back when the computer does, and there is an answer to show before
                std::thread::spawn(|| {
                    std::thread::sleep(Duration::from_secs(2));
                    unsafe { SetSuspendState(false, false, false) }
                });
                true
            }
        };
        if done { Ok(()) } else { Err(format!("ExitWindowsEx: {}", unsafe { GetLastError() })) }
    }

    fn notify(&self, text: &str) {
        let (text, silent) = (text.to_string(), self.silent);
        if !silent {
            std::thread::spawn(move || show(&text));
        }
    }

    fn ring(&self, on: bool) {
        let windows = std::env::var("SystemRoot").unwrap_or("C:\\Windows".into());
        let sound = wide(&format!("{windows}\\Media\\Alarm01.wav"));
        unsafe {
            if on && !self.silent {
                PlaySoundW(sound.as_ptr(), std::ptr::null_mut(), SND_FILENAME | SND_ASYNC | SND_LOOP | SND_NODEFAULT);
            } else {
                PlaySoundW(null(), std::ptr::null_mut(), 0);
            }
        }
    }

    fn players(&self) -> Result<Vec<Player>, String> {
        media::players().map_err(|e| format!("what is playing: {e}"))
    }

    fn press(&self, player: &str, key: Key) -> Result<bool, String> {
        media::press(player, key).map_err(|e| format!("{key:?}: {e}"))
    }

    fn access(&self) -> Option<Access> {
        vault::read(vault::SPOTIFY)
    }

    fn keep(&self, access: &Access) -> Result<(), String> {
        vault::write(vault::SPOTIFY, access)
    }

    fn web(&self, ask: &Ask) -> Result<Answer, String> {
        web::send(ask)
    }
}

#[cfg(test)]
mod tests {
    use windows_sys::Win32::System::JobObjects::{AssignProcessToJobObject, CreateJobObjectW, IsProcessInJob};

    use super::super::apps;
    use super::*;

    /// With nothing to see: a script that writes who it is, and whether it has what this one has.
    /// It is to have nothing of this one, nor to end with it.
    #[test]
    #[ignore = "it opens a program"]
    fn what_opens_a_program() {
        let folder = std::env::temp_dir().join(format!("luna_open_{}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        let (script, out) = (folder.join("a.vbs"), folder.join("a.txt"));
        let wmi = "GetObject(\"winmgmts:\").ExecQuery(\"SELECT * FROM Win32_Process WHERE Name='wscript.exe'\")";
        let text = format!(
            "Set f = CreateObject(\"Scripting.FileSystemObject\").CreateTextFile(\"{}\")\r\n\
             Set e = CreateObject(\"WScript.Shell\").Environment(\"Process\")\r\n\
             For Each p In {wmi}\r\nIf InStr(p.CommandLine, \"{}\") Then pid = p.ProcessId\r\nNext\r\n\
             f.Write \"cargo=\" & e(\"CARGO\") & \" pid=\" & pid & \" end\"\r\nf.Close\r\nWScript.Sleep 2000\r\n",
            out.display(),
            script.display()
        );
        let job = unsafe { CreateJobObjectW(null(), null()) };
        assert_ne!(unsafe { AssignProcessToJobObject(job, GetCurrentProcess()) }, 0);
        std::fs::write(&script, text).unwrap();
        let script = script.display().to_string();
        Windows { silent: true }.open(&App { name: "x".into(), id: script.clone(), file: script }, true).unwrap();
        let read = || std::fs::read_to_string(&out).unwrap_or_default();
        for _ in 0..100 {
            if read().contains("end") {
                break;
            }
            std::thread::sleep(Duration::from_millis(50));
        }
        println!("{:?}", read());
        // cargo gives its own path to what it runs, and the desktop knows nothing of it
        let text = read();
        assert!(text.starts_with("cargo= "));
        let pid = text.split(['=', ' ']).nth(3).unwrap().parse().unwrap();
        let mut with_this = 1;
        unsafe {
            let process = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid);
            assert_ne!(IsProcessInJob(process, job, &mut with_this), 0);
            CloseHandle(process);
        }
        assert_eq!(with_this, 0, "it would end with this one");
        std::fs::remove_dir_all(folder).unwrap();
    }

    /// It only asks for the right to: nothing is turned off.
    #[test]
    fn it_may_turn_the_computer_off() {
        may_shut_down().unwrap();
    }

    /// Only how many: what plays here is of whoever uses this computer.
    #[test]
    #[ignore = "it reads what this computer is playing"]
    fn what_plays_here() {
        let start = Instant::now();
        let all = Windows::new().players().unwrap();
        println!(
            "{} player(s), {} with a title, in {} ms",
            all.len(),
            all.iter().filter(|p| !p.title.is_empty()).count(),
            start.elapsed().as_millis()
        );
    }

    /// With a login that does not exist: it is how one that is over looks.
    #[test]
    #[ignore = "it uses the internet"]
    fn spotify_answers() {
        let body = web::form(&[("grant_type", "refresh_token"), ("refresh_token", "none"), ("client_id", &"0".repeat(32))]);
        let start = Instant::now();
        let answer = Windows::new()
            .web(&Ask { method: "POST", url: super::super::spotify::TOKEN, token: None, body: Some((web::FORM, &body)) })
            .unwrap();
        println!("{} {} in {} ms", answer.status, answer.body, start.elapsed().as_millis());
        assert!(answer.status == 400 && answer.body.contains("\"error\":\"invalid_grant\""));
    }

    /// It is there for some seconds, and an error is written.
    #[test]
    #[ignore = "it shows a notification"]
    fn a_notification() {
        show("Isto é só um teste.");
    }

    /// What this computer has: cargo test -p luna_brain -- --ignored --nocapture this_computer
    #[test]
    #[ignore = "it depends on the computer"]
    fn this_computer() {
        let computer = Windows { silent: true };
        let start = Instant::now();
        let all = computer.apps().unwrap();
        let (n, browser) = (all.len(), computer.browser());
        let apps = apps::choose(all, browser.clone());
        let told = apps::told(&apps).len();
        println!("{n} in the menu, {} programs ({} ms), {told} for the model", apps.len(), start.elapsed().as_millis());
        println!("pages open with {browser}");
        apps.iter().for_each(|a| println!("  {} | {} | {}", a.name, a.id, a.file));
        let start = Instant::now();
        let windows = computer.windows();
        println!("{} windows ({} ms): {:?}", windows.len(), start.elapsed().as_millis(), apps::open_now(&windows, &apps));
        assert!(!apps.is_empty() && !browser.is_empty());
    }
}
