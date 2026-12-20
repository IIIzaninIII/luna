//! Processo "educado" para ficar ligado 24/7: prioridade abaixo do normal e EcoQoS.
//! Não chama timeBeginPeriod (e ainda pede ao Windows para ignorar resolução de timer).

use windows_sys::Win32::System::SystemInformation::{GetLocalTime};
use windows_sys::Win32::System::Threading::{
    BELOW_NORMAL_PRIORITY_CLASS, GetCurrentProcess, PROCESS_POWER_THROTTLING_CURRENT_VERSION,
    PROCESS_POWER_THROTTLING_EXECUTION_SPEED, PROCESS_POWER_THROTTLING_IGNORE_TIMER_RESOLUTION,
    PROCESS_POWER_THROTTLING_STATE, ProcessPowerThrottling, SetPriorityClass, SetProcessInformation,
};

pub fn economizar() -> Result<(), String> {
    unsafe {
        let eu = GetCurrentProcess();
        if SetPriorityClass(eu, BELOW_NORMAL_PRIORITY_CLASS) == 0 {
            return Err(format!("SetPriorityClass falhou: {}", std::io::Error::last_os_error()));
        }
        let mascara = PROCESS_POWER_THROTTLING_EXECUTION_SPEED | PROCESS_POWER_THROTTLING_IGNORE_TIMER_RESOLUTION;
        let estado = PROCESS_POWER_THROTTLING_STATE {
            Version: PROCESS_POWER_THROTTLING_CURRENT_VERSION,
            ControlMask: mascara,
            StateMask: mascara,
        };
        let ok = SetProcessInformation(
            eu,
            ProcessPowerThrottling,
            &estado as *const _ as *const _,
            std::mem::size_of::<PROCESS_POWER_THROTTLING_STATE>() as u32,
        );
        if ok == 0 {
            return Err(format!("SetProcessInformation (EcoQoS) falhou: {}", std::io::Error::last_os_error()));
        }
    }
    Ok(())
}

/// Tira a thread atual do EcoQoS (o processo continua nele). Usado na thread de captura do cpal:
/// com EcoQoS ela às vezes atrasava e o WASAPI perdia amostras (descontinuidade).
pub fn thread_sem_eco() {
    use windows_sys::Win32::System::Threading::{
        GetCurrentThread, SetThreadInformation, THREAD_POWER_THROTTLING_CURRENT_VERSION,
        THREAD_POWER_THROTTLING_EXECUTION_SPEED, THREAD_POWER_THROTTLING_STATE, ThreadPowerThrottling,
    };
    let estado = THREAD_POWER_THROTTLING_STATE {
        Version: THREAD_POWER_THROTTLING_CURRENT_VERSION,
        ControlMask: THREAD_POWER_THROTTLING_EXECUTION_SPEED,
        StateMask: 0, // controlado por nós e desligado = HighQoS
    };
    unsafe {
        SetThreadInformation(
            GetCurrentThread(),
            ThreadPowerThrottling,
            &estado as *const _ as *const _,
            std::mem::size_of::<THREAD_POWER_THROTTLING_STATE>() as u32,
        );
    }
}

/// Hora local "AAAA-MM-DD HH:MM:SS".
pub fn agora() -> String {
    unsafe {
        let mut t = std::mem::zeroed();
        GetLocalTime(&mut t);
        format!(
            "{:04}-{:02}-{:02} {:02}:{:02}:{:02}",
            t.wYear, t.wMonth, t.wDay, t.wHour, t.wMinute, t.wSecond
        )
    }
}

/// Devolve ao Windows as páginas do working set que não estão em uso (as do carregamento do
/// modelo); as que a inferência usa voltam sozinhas.
pub fn aparar_memoria() {
    use windows_sys::Win32::System::Threading::SetProcessWorkingSetSize;
    unsafe {
        SetProcessWorkingSetSize(GetCurrentProcess(), usize::MAX, usize::MAX);
    }
}
