//! Windows 控制台模式与可取消的输入读取。控制台模式由终端持有，读线程只持有独立的输入句柄。
use crossterm_winapi::{ConsoleMode, Handle};
use std::io::{self, IsTerminal};
use std::os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle, RawHandle};
use std::ptr::{null, null_mut};
use std::sync::{mpsc, Arc};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

const VT_INPUT: u32 = 0x200;
const EXTENDED: u32 = 0x80;
const QUICK_EDIT: u32 = 0x40;
const RAW_CLEAR: u32 = VT_INPUT | QUICK_EDIT | 0x10 | 7; // 鼠标、回显、行输入、系统处理
const VT_OUTPUT: u32 = 5; // 处理控制字符及 VT 序列

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Strategy {
    Vt,
    Legacy,
    Pipe,
}

trait ConsoleModeOps {
    fn get(&self) -> io::Result<u32>;
    fn set(&self, mode: u32) -> io::Result<()>;
}
impl ConsoleModeOps for ConsoleMode {
    fn get(&self) -> io::Result<u32> {
        self.mode()
    }
    fn set(&self, mode: u32) -> io::Result<()> {
        self.set_mode(mode)
    }
}

struct Mode<M: ConsoleModeOps> {
    handle: M,
    original: u32,
    active: u32,
    input: bool,
}
impl<M: ConsoleModeOps> Mode<M> {
    fn enter(handle: M, input: bool) -> io::Result<Self> {
        let original = handle.get()?;
        let active = if input {
            (original & !RAW_CLEAR) | EXTENDED | VT_INPUT
        } else {
            original | VT_OUTPUT
        };
        let mut mode = Self {
            handle,
            original,
            active,
            input,
        };
        if let Err(e) = mode.handle.set(active) {
            if !input {
                return Err(io::Error::new(
                    e.kind(),
                    format!("无法启用 VT 输出，请使用 Windows Terminal 或 -p 模式：{e}"),
                ));
            }
            mode.active &= !VT_INPUT;
            mode.handle.set(mode.active)?;
        }
        // 宿主可能规范化保留位，以实际生效值作为漂移检测基准。
        mode.active = mode.handle.get()?;
        Ok(mode)
    }
    fn heal(&self) {
        if self.handle.get().is_ok_and(|m| m != self.active) {
            let _ = self.handle.set(self.active);
        }
    }
}
impl<M: ConsoleModeOps> Drop for Mode<M> {
    fn drop(&mut self) {
        // 快速编辑位仅在携带 EXTENDED 时生效，之后再还原标志位本身。
        if self.input {
            let _ = self.handle.set(self.original | EXTENDED);
        }
        let _ = self.handle.set(self.original);
    }
}

// 字段按声明顺序释放，最后恢复输出。
pub(super) struct SavedConsoleModes {
    input: Option<Mode<ConsoleMode>>,
    output: Mode<ConsoleMode>,
}
impl SavedConsoleModes {
    pub(super) fn enter() -> io::Result<Self> {
        let output = Mode::enter(ConsoleMode::from(Handle::current_out_handle()?), false)?;
        let input = if io::stdin().is_terminal() {
            Some(Mode::enter(
                ConsoleMode::from(Handle::current_in_handle()?),
                true,
            )?)
        } else {
            None
        };
        Ok(Self { input, output })
    }
    pub(super) fn strategy(&self) -> Strategy {
        match &self.input {
            None => Strategy::Pipe,
            Some(m) if m.active & VT_INPUT == 0 => Strategy::Legacy,
            Some(_) => Strategy::Vt,
        }
    }
    pub(super) fn heal_if_drifted(&self) {
        if let Some(input) = &self.input {
            input.heal();
        }
        self.output.heal();
    }
}

// INPUT_RECORD 的联合体大小为 16、对齐为 4；仅当类型为 KEY_EVENT 时解释各字段。
#[repr(C)]
#[derive(Default, Clone, Copy)]
struct Record {
    kind: u16,
    padding: u16,
    down: i32,
    repeat: u16,
    vk: u16,
    scan: u16,
    ch: u16,
    state: u32,
}
#[link(name = "kernel32")]
extern "system" {
    fn CreateEventW(attr: RawHandle, manual: i32, initial: i32, name: *const u16) -> RawHandle;
    fn SetEvent(event: RawHandle) -> i32;
    fn WaitForMultipleObjects(n: u32, handles: *const RawHandle, all: i32, timeout: u32) -> u32;
    fn CancelSynchronousIo(thread: RawHandle) -> i32;
    fn PeekConsoleInputW(h: RawHandle, buf: *mut Record, n: u32, read: *mut u32) -> i32;
    fn ReadConsoleInputW(h: RawHandle, buf: *mut Record, n: u32, read: *mut u32) -> i32;
    fn ReadConsoleW(h: RawHandle, buf: *mut u16, n: u32, read: *mut u32, control: RawHandle)
        -> i32;
    fn ReadFile(h: RawHandle, buf: *mut u8, n: u32, read: *mut u32, overlapped: RawHandle) -> i32;
}

#[derive(Default)]
struct Decoder(Option<u16>);
impl Decoder {
    fn text(&mut self, units: &[u16], out: &mut String) {
        let mut iter = self
            .0
            .take()
            .into_iter()
            .chain(units.iter().copied())
            .peekable();
        while let Some(u) = iter.next() {
            if (0xd800..=0xdbff).contains(&u) {
                match iter.peek().copied() {
                    None => {
                        self.0 = Some(u);
                        break;
                    }
                    Some(v @ 0xdc00..=0xdfff) => {
                        iter.next();
                        let cp = 0x10000 + ((u as u32 - 0xd800) << 10) + (v as u32 - 0xdc00);
                        out.push(char::from_u32(cp).unwrap_or(char::REPLACEMENT_CHARACTER));
                        continue;
                    }
                    _ => {}
                }
            }
            out.push(char::from_u32(u.into()).unwrap_or(char::REPLACEMENT_CHARACTER));
        }
    }
    fn key(&mut self, r: Record, out: &mut String) {
        if r.kind != 1 || r.down == 0 {
            return;
        }
        let alt = r.state & 3 != 0;
        let ctrl = r.state & 12 != 0;
        let shift = r.state & 16 != 0;
        let modifier = 1 + u8::from(shift) + 2 * u8::from(alt) + 4 * u8::from(ctrl);
        let special = match r.vk {
            0x23..=0x28 => Some((1, b"FHDACB"[(r.vk - 0x23) as usize] as char)),
            0x21 | 0x22 => Some((r.vk - 0x21 + 5, '~')),
            0x2d | 0x2e => Some((r.vk - 0x2d + 2, '~')),
            0x70..=0x73 => Some((1, (b'P' + (r.vk - 0x70) as u8) as char)),
            0x74..=0x7b => Some((
                [15, 17, 18, 19, 20, 21, 23, 24][(r.vk - 0x74) as usize],
                '~',
            )),
            _ => None,
        };
        let seq = special.map(|(n, c)| {
            if modifier != 1 {
                format!("\x1b[{n};{modifier}{c}")
            } else if c == '~' {
                format!("\x1b[{n}~")
            } else if r.vk >= 0x70 {
                format!("\x1bO{c}")
            } else {
                format!("\x1b[{c}")
            }
        });
        for _ in 0..r.repeat.max(1) {
            if let Some(s) = &seq {
                out.push_str(s);
                continue;
            }
            if r.vk == 9 && shift {
                out.push_str("\x1b[Z");
                continue;
            }
            let u = match r.vk {
                8 if !ctrl => 127,
                8 | 9 | 13 | 27 => r.vk,
                _ => r.ch,
            };
            if u != 0 {
                if alt && !(ctrl && u >= 32) && self.0.is_none() {
                    out.push('\x1b');
                }
                self.text(&[u], out);
            }
        }
    }
}

pub(super) struct WinInputReader {
    event: Arc<OwnedHandle>,
    thread: Option<JoinHandle<()>>,
}
impl WinInputReader {
    pub(super) fn start(strategy: Strategy, tx: mpsc::Sender<Vec<u8>>) -> io::Result<Self> {
        // 安全：匿名手动复位事件，无名称或安全描述符。成功返回的句柄由 OwnedHandle 唯一接管。
        let raw = unsafe { CreateEventW(null_mut(), 1, 0, null()) };
        if raw.is_null() {
            return Err(io::Error::last_os_error());
        }
        // 安全：已检查非空，未向其他所有者转移句柄。
        let event = Arc::new(unsafe { OwnedHandle::from_raw_handle(raw) });
        let stop = event.clone();
        let input = if strategy == Strategy::Pipe {
            Handle::input_handle()?
        } else {
            Handle::current_in_handle()?
        };
        let thread = thread::Builder::new()
            .name("pi-tui-win-reader".into())
            .spawn(move || {
                let h = *input as RawHandle;
                let handles = [stop.as_raw_handle(), h];
                let mut decoder = Decoder::default();
                loop {
                    let mut n = 0;
                    let bytes = if strategy == Strategy::Pipe {
                        // 安全：检查仍由闭包持有的停止事件，避免连续管道数据阻碍停机。
                        if unsafe { WaitForMultipleObjects(1, handles.as_ptr(), 0, 0) } != 258 {
                            break;
                        }
                        let mut b = [0u8; 8192];
                        // 安全：同步读取，句柄及缓冲区在调用期间存活，长度按字节计。
                        if unsafe {
                            ReadFile(h, b.as_mut_ptr(), b.len() as u32, &mut n, null_mut())
                        } == 0
                            || n == 0
                        {
                            break;
                        }
                        b[..(n as usize).min(b.len())].to_vec()
                    } else {
                        // 安全：两个句柄由闭包捕获，停止事件优先。
                        if unsafe { WaitForMultipleObjects(2, handles.as_ptr(), 0, u32::MAX) } != 1
                        {
                            break;
                        }
                        let mut records = [Record::default(); 64];
                        let mut text = String::new();
                        // 安全：记录布局与 INPUT_RECORD 一致，预览只写入一个元素。
                        if unsafe { PeekConsoleInputW(h, records.as_mut_ptr(), 1, &mut n) } == 0 {
                            break;
                        }
                        if n == 0 {
                            continue;
                        }
                        if strategy == Strategy::Legacy || records[0].kind != 1 {
                            let count = if strategy == Strategy::Legacy {
                                records.len()
                            } else {
                                1
                            };
                            n = 0;
                            // 安全：最多写入 records.len() 条；VT 路径只移除队首非键盘事件。
                            if unsafe {
                                ReadConsoleInputW(h, records.as_mut_ptr(), count as u32, &mut n)
                            } == 0
                            {
                                break;
                            }
                            if strategy == Strategy::Legacy {
                                for r in records.into_iter().take(n as usize) {
                                    decoder.key(r, &mut text);
                                }
                            }
                        } else {
                            // 取消时不能复用 PeekConsoleInputW 返回的记录数。
                            n = 0;
                            let mut buf = [0u16; 2048];
                            // 安全：缓冲区容量按 UTF-16 码元计，不提供控制结构。
                            if unsafe {
                                ReadConsoleW(
                                    h,
                                    buf.as_mut_ptr(),
                                    buf.len() as u32,
                                    &mut n,
                                    null_mut(),
                                )
                            } == 0
                                || n == 0
                            {
                                break;
                            }
                            decoder.text(&buf[..(n as usize).min(buf.len())], &mut text);
                        }
                        text.into_bytes()
                    };
                    // 部分宿主取消同步读取时仍会返回数据，不把停机后的残留交给下一轮。
                    // 安全：首个句柄为闭包持有的停止事件，仅做非阻塞查询。
                    if unsafe { WaitForMultipleObjects(1, handles.as_ptr(), 0, 0) } != 258 {
                        break;
                    }
                    if !bytes.is_empty() && tx.send(bytes).is_err() {
                        break;
                    }
                }
            })?;
        Ok(Self {
            event,
            thread: Some(thread),
        })
    }
    pub(super) fn signal_stop(&self) {
        // 安全：事件由 self 持有。
        unsafe {
            SetEvent(self.event.as_raw_handle());
        }
    }
}
impl Drop for WinInputReader {
    fn drop(&mut self) {
        self.signal_stop();
        if let Some(t) = self.thread.take() {
            let until = Instant::now() + Duration::from_millis(200);
            while !t.is_finished() && Instant::now() < until {
                // 安全：线程尚未 join，句柄有效。重试覆盖刚进入阻塞读取的竞态。
                unsafe {
                    CancelSynchronousIo(t.as_raw_handle());
                }
                thread::sleep(Duration::from_millis(2));
            }
            if t.is_finished() {
                let _ = t.join();
            }
        }
    }
}

#[cfg(test)]
pub(super) fn check_blocked_read_cancellation() {
    // 仅供独立控制台子进程调用，注入无字符松键以进入阻塞的 ReadConsoleW。
    extern "system" {
        fn WriteConsoleInputW(h: RawHandle, data: *const Record, n: u32, written: *mut u32) -> i32;
    }
    let handle = Handle::current_in_handle().unwrap();
    let h = *handle as RawHandle;
    let (tx, rx) = mpsc::channel();
    let reader = WinInputReader::start(Strategy::Vt, tx).unwrap();
    let mut record = Record {
        kind: 1,
        vk: 0x10,
        repeat: 1,
        ..Record::default()
    };
    let mut n = 0;
    // 安全：控制台句柄有效，记录与计数地址在整个调用期间存活。
    assert_ne!(unsafe { WriteConsoleInputW(h, &record, 1, &mut n) }, 0);
    assert_eq!(n, 1);
    let deadline = Instant::now() + Duration::from_secs(2);
    loop {
        // 安全：与写入使用同一有效句柄，预览最多一个记录。
        assert_ne!(unsafe { PeekConsoleInputW(h, &mut record, 1, &mut n) }, 0);
        if n == 0 {
            break;
        }
        assert!(Instant::now() < deadline, "读线程未消费松键");
        thread::sleep(Duration::from_millis(2));
    }
    assert!(matches!(rx.try_recv(), Err(mpsc::TryRecvError::Empty)));
    drop(reader);
    // 若仅在 200ms 超时后丢弃线程句柄，发送端仍存活，此处就会失败。
    assert!(matches!(
        rx.try_recv(),
        Err(mpsc::TryRecvError::Disconnected)
    ));
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    struct Mock<'a>(&'a Cell<u32>, u32);
    impl ConsoleModeOps for Mock<'_> {
        fn get(&self) -> io::Result<u32> {
            Ok(self.0.get())
        }
        fn set(&self, mode: u32) -> io::Result<()> {
            if mode & self.1 != 0 {
                return Err(io::Error::other("模拟模式设置失败"));
            }
            self.0.set(mode);
            Ok(())
        }
    }

    #[test]
    fn mode_bit_math_and_quick_edit_restore() {
        let state = Cell::new(0x5f);
        let m = Mode::enter(Mock(&state, 0), true).unwrap();
        assert_eq!(state.get(), 0x288);
        state.set(7);
        m.heal();
        assert_eq!(state.get(), 0x288);
        drop(m);
        assert_eq!(state.get(), 0x5f);
    }

    #[test]
    fn rollback_on_partial_set_mode_failure() {
        let input = Cell::new(7);
        let output = Cell::new(2);
        let attempt = |reject| -> io::Result<()> {
            let _out = Mode::enter(Mock(&output, 0), false)?;
            assert_eq!(output.get(), 7);
            let _in = Mode::enter(Mock(&input, reject), true)?;
            assert_eq!(input.get(), EXTENDED);
            Ok(())
        };
        attempt(VT_INPUT).unwrap();
        assert!(attempt(EXTENDED).is_err());
        assert_eq!(output.get(), 2);
        assert_eq!(input.get(), 7);
    }

    #[test]
    fn legacy_key_record_to_vt_translation() {
        let mut d = Decoder::default();
        for (vk, state, ch, expected) in [
            (0x26, 0, 0, "\x1b[A"),
            (0x28, 0, 0, "\x1b[B"),
            (0x25, 0, 0, "\x1b[D"),
            (0x27, 0, 0, "\x1b[C"),
            (0x26, 8, 0, "\x1b[1;5A"),
            (0x28, 0xb0, 0, "\x1b[1;2B"),
            (13, 0, 0, "\r"),
            (27, 0, 0, "\x1b"),
            (9, 0, 0, "\t"),
            (9, 16, 0, "\x1b[Z"),
            (8, 0, 0, "\x7f"),
            (8, 4, 0, "\x08"),
            (69, 9, 0x20ac, "€"),
            (0, 0, 0xd83e, ""),
            (0, 0, 0xdd80, "🦀"),
        ] {
            let mut out = String::new();
            d.key(
                Record {
                    kind: 1,
                    down: 1,
                    vk,
                    state,
                    ch,
                    ..Record::default()
                },
                &mut out,
            );
            assert_eq!(out, expected);
        }
    }
}
