//! A notification of Luna's own, for when there is no Explorer to show those of Windows.

use std::ptr::{null, null_mut};
use std::time::{Duration, Instant};

use luna_common::note;
use luna_common::process;
use windows_sys::Win32::Foundation::{GetLastError, HWND, LPARAM, LRESULT, RECT, WPARAM};
use windows_sys::Win32::Graphics::Dwm::{DWMWA_WINDOW_CORNER_PREFERENCE, DWMWCP_ROUND, DwmSetWindowAttribute};
use windows_sys::Win32::Graphics::Gdi::{
    BeginPaint, CLEARTYPE_QUALITY, CreateFontW, CreateSolidBrush, DT_CALCRECT, DT_NOPREFIX, DT_WORDBREAK, DeleteObject,
    DrawTextW, EndPaint, FW_NORMAL, FW_SEMIBOLD, FillRect, GetDC, HDC, PAINTSTRUCT, ReleaseDC, SelectObject, SetBkMode,
    SetTextColor, TRANSPARENT,
};
use windows_sys::Win32::System::LibraryLoader::GetModuleHandleW;
use windows_sys::Win32::UI::HiDpi::{
    DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2, GetDpiForSystem, SetThreadDpiAwarenessContext,
};
use windows_sys::Win32::UI::WindowsAndMessaging::{
    CreateWindowExW, DefWindowProcW, DestroyWindow, DispatchMessageW, GetClientRect, GetWindowTextW, IDC_ARROW, IsWindow,
    LoadCursorW, PM_REMOVE, PeekMessageW, RegisterClassW, SPI_GETWORKAREA, SW_SHOWNOACTIVATE, ShowWindow,
    SystemParametersInfoW, WM_LBUTTONUP, WM_PAINT, WNDCLASSW, WS_EX_NOACTIVATE, WS_EX_TOOLWINDOW, WS_EX_TOPMOST, WS_POPUP,
};

/// Before the scale of the screen.
const WIDTH: i32 = 380;
const EDGE: i32 = 18;
const TITLE: i32 = 28;
/// In 0x00BBGGRR.
const BACK: u32 = 0x002B2B2B;
const NAME: u32 = 0x003CB4F0;
const TEXT: u32 = 0x00F0F0F0;

fn wide(text: &str) -> Vec<u16> {
    text.encode_utf16().chain([0]).collect()
}

fn scaled(n: i32) -> i32 {
    n * unsafe { GetDpiForSystem() } as i32 / 96
}

/// Writes in `area`, or only makes it as high as the text needs.
unsafe fn write(to: HDC, text: &[u16], area: &mut RECT, (size, weight, color): (i32, u32, u32), measure: bool) {
    unsafe {
        let face = wide("Segoe UI");
        let quality = CLEARTYPE_QUALITY as u32;
        let font = CreateFontW(-scaled(size), 0, 0, 0, weight as i32, 0, 0, 0, 0, 0, 0, quality, 0, face.as_ptr());
        let before = SelectObject(to, font);
        SetBkMode(to, TRANSPARENT as i32);
        SetTextColor(to, color);
        let how = DT_WORDBREAK | DT_NOPREFIX | if measure { DT_CALCRECT } else { 0 };
        DrawTextW(to, text.as_ptr(), -1, area, how);
        SelectObject(to, before);
        DeleteObject(font);
    }
}

const BODY: (i32, u32, u32) = (16, FW_NORMAL, TEXT);

unsafe extern "system" fn on(window: HWND, message: u32, w: WPARAM, l: LPARAM) -> LRESULT {
    unsafe {
        match message {
            WM_PAINT => {
                let mut paint: PAINTSTRUCT = std::mem::zeroed();
                let to = BeginPaint(window, &mut paint);
                let mut all: RECT = std::mem::zeroed();
                GetClientRect(window, &mut all);
                let back = CreateSolidBrush(BACK);
                FillRect(to, &all, back);
                DeleteObject(back);
                let edge = scaled(EDGE);
                let mut area = RECT { left: edge, top: edge, right: all.right - edge, bottom: all.bottom };
                write(to, &wide("Luna"), &mut area, (15, FW_SEMIBOLD, NAME), false);
                area.top += scaled(TITLE);
                let mut text = [0; 1024];
                GetWindowTextW(window, text.as_mut_ptr(), text.len() as i32);
                write(to, &text, &mut area, BODY, false);
                EndPaint(window, &paint);
                0
            }
            // whoever clicks has read it
            WM_LBUTTONUP => {
                DestroyWindow(window);
                0
            }
            _ => DefWindowProcW(window, message, w, l),
        }
    }
}

/// In the corner of the screen, over the rest and without taking the keyboard, for as long as this takes.
pub fn show(text: &str, time: Duration) {
    unsafe {
        SetThreadDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
        let (class, text, this) = (wide("LunaNotice"), wide(text), GetModuleHandleW(null()));
        let mut kind: WNDCLASSW = std::mem::zeroed();
        kind.lpfnWndProc = Some(on);
        (kind.hInstance, kind.lpszClassName) = (this, class.as_ptr());
        kind.hCursor = LoadCursorW(null_mut(), IDC_ARROW);
        // from the second time on it is already there
        RegisterClassW(&kind);

        let (width, edge) = (scaled(WIDTH), scaled(EDGE));
        let mut area = RECT { left: 0, top: 0, right: width - 2 * edge, bottom: 0 };
        let screen = GetDC(null_mut());
        write(screen, &text, &mut area, BODY, true);
        ReleaseDC(null_mut(), screen);
        let height = area.bottom + scaled(TITLE) + 2 * edge;
        let mut free: RECT = std::mem::zeroed();
        SystemParametersInfoW(SPI_GETWORKAREA, 0, &raw mut free as *mut _, 0);
        let window = CreateWindowExW(
            WS_EX_TOPMOST | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE,
            class.as_ptr(),
            text.as_ptr(),
            WS_POPUP,
            free.right - width - edge,
            free.bottom - height - edge,
            width,
            height,
            null_mut(),
            null_mut(),
            this,
            null(),
        );
        if window.is_null() {
            return note!("{} no notice: {}", process::now(), GetLastError());
        }
        let round = DWMWCP_ROUND;
        let size = size_of_val(&round) as u32;
        DwmSetWindowAttribute(window, DWMWA_WINDOW_CORNER_PREFERENCE as u32, &raw const round as *const _, size);
        ShowWindow(window, SW_SHOWNOACTIVATE);
        let end = Instant::now() + time;
        while Instant::now() < end && IsWindow(window) != 0 {
            let mut message = std::mem::zeroed();
            while PeekMessageW(&mut message, null_mut(), 0, 0, PM_REMOVE) != 0 {
                DispatchMessageW(&message);
            }
            std::thread::sleep(Duration::from_millis(50));
        }
        if IsWindow(window) != 0 {
            DestroyWindow(window);
        }
    }
}
