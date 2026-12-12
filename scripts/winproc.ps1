# The process the container was: started with its output going to files, waited for, and stopped through the console event
# tensorfold-native handles (the README's Windows 11 ARM64 section: "Ctrl+C (or closing the console) stops it cleanly").
# PowerShell 5.1's Start-Process refuses an environment that carries both HTTPS_PROXY and https_proxy (its own copy is a
# case-insensitive dictionary), which Git for Windows and most CI images set; CreateProcess has no such trouble, and this
# helper takes the same arguments the `docker run` in start.sh took.
if (-not ('TfWinProc' -as [type])) {
    Add-Type -TypeDefinition @'
using System;
using System.Runtime.InteropServices;
using System.Threading;

public static class TfWinProc {
    [StructLayout(LayoutKind.Sequential, CharSet = CharSet.Unicode)]
    private struct STARTUPINFO {
        public int cb;
        public string lpReserved;
        public string lpDesktop;
        public string lpTitle;
        public int dwX, dwY, dwXSize, dwYSize, dwXCountChars, dwYCountChars, dwFillAttribute, dwFlags;
        public short wShowWindow, cbReserved2;
        public IntPtr lpReserved2, hStdInput, hStdOutput, hStdError;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct PROCESS_INFORMATION {
        public IntPtr hProcess, hThread;
        public int dwProcessId, dwThreadId;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct SECURITY_ATTRIBUTES {
        public int nLength;
        public IntPtr lpSecurityDescriptor;
        public int bInheritHandle;
    }

    [DllImport("kernel32.dll", SetLastError = true, CharSet = CharSet.Unicode)]
    private static extern bool CreateProcess(string app, string cmdline, IntPtr procAttr, IntPtr threadAttr,
        bool inheritHandles, uint flags, IntPtr env, string cwd, ref STARTUPINFO si, out PROCESS_INFORMATION pi);

    [DllImport("kernel32.dll", SetLastError = true, CharSet = CharSet.Unicode)]
    private static extern IntPtr CreateFile(string name, uint access, uint share, ref SECURITY_ATTRIBUTES sa,
        uint disposition, uint flags, IntPtr template);

    [DllImport("kernel32.dll", SetLastError = true)]
    private static extern bool CloseHandle(IntPtr h);

    [DllImport("kernel32.dll", SetLastError = true)]
    private static extern bool AttachConsole(uint pid);

    [DllImport("kernel32.dll", SetLastError = true)]
    private static extern bool FreeConsole();

    [DllImport("kernel32.dll", SetLastError = true)]
    private static extern bool SetConsoleCtrlHandler(IntPtr handler, bool add);

    [DllImport("kernel32.dll", SetLastError = true)]
    private static extern bool GenerateConsoleCtrlEvent(uint evt, uint group);

    [DllImport("kernel32.dll", SetLastError = true)]
    private static extern IntPtr OpenProcess(uint access, bool inherit, int pid);

    [DllImport("kernel32.dll", SetLastError = true)]
    private static extern uint WaitForSingleObject(IntPtr handle, uint ms);

    private const uint GENERIC_WRITE = 0x40000000;
    private const uint FILE_SHARE_READ = 1, FILE_SHARE_WRITE = 2;
    private const uint CREATE_ALWAYS = 2, OPEN_EXISTING = 3;
    private const uint FILE_ATTRIBUTE_NORMAL = 0x80;
    private const uint STARTF_USESTDHANDLES = 0x100;
    private const uint STARTF_USESHOWWINDOW = 0x1;
    private const uint SW_HIDE = 0;
    // Its own console, so the server's lifetime is its own: a console it shared with the launching shell would stop it
    // when that shell's window closes (the README's Windows 11 ARM64 section: closing the console stops it cleanly), and a Ctrl+C to that
    // console would reach the shell too. The console is created hidden.
    private const uint CREATE_NEW_CONSOLE = 0x10;
    private const uint SYNCHRONIZE = 0x00100000;
    private static readonly IntPtr INVALID_HANDLE = new IntPtr(-1);

    private static IntPtr OpenLog(string path, uint disposition) {
        SECURITY_ATTRIBUTES sa = new SECURITY_ATTRIBUTES();
        sa.nLength = Marshal.SizeOf(sa);
        sa.bInheritHandle = 1;
        return CreateFile(path, GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE, ref sa, disposition,
            FILE_ATTRIBUTE_NORMAL, IntPtr.Zero);
    }

    private static int lastError;

    /// The Win32 error code of the most recent failed Start/Run; 0 when it succeeded. Read THIS, not
    /// Marshal.GetLastWin32Error(): the handle cleanup after a failure (CloseHandle of zero/invalid handles)
    /// overwrites the code with ERROR_INVALID_HANDLE(6), which is what the user was being told instead.
    public static int LastError { get { return lastError; } }

    private static bool Create(string exe, string args, string workdir, string outPath, string errPath,
        out PROCESS_INFORMATION pi) {
        pi = new PROCESS_INFORMATION();
        STARTUPINFO si = new STARTUPINFO();
        si.cb = Marshal.SizeOf(si);
        si.dwFlags = (int)(STARTF_USESTDHANDLES | STARTF_USESHOWWINDOW);
        si.wShowWindow = (short)SW_HIDE;
        lastError = 0;
        IntPtr hOut = OpenLog(outPath, CREATE_ALWAYS);
        if (hOut == INVALID_HANDLE) { lastError = Marshal.GetLastWin32Error(); return false; }
        IntPtr hErr = OpenLog(errPath, CREATE_ALWAYS);
        if (hErr == INVALID_HANDLE) { lastError = Marshal.GetLastWin32Error(); CloseHandle(hOut); return false; }
        si.hStdOutput = hOut;
        si.hStdError = hErr;
        si.hStdInput = IntPtr.Zero;
        bool ok = CreateProcess(exe, "\"" + exe + "\" " + args, IntPtr.Zero, IntPtr.Zero, true, CREATE_NEW_CONSOLE,
            IntPtr.Zero, workdir, ref si, out pi);
        // Read the code at the failing call, before anything else can overwrite it.
        lastError = ok ? 0 : Marshal.GetLastWin32Error();
        CloseHandle(hOut);
        CloseHandle(hErr);
        if (!ok) {
            if (pi.hThread != IntPtr.Zero) CloseHandle(pi.hThread);
            if (pi.hProcess != IntPtr.Zero) CloseHandle(pi.hProcess);
        }
        return ok;
    }

    /// Start `exe` with `args`, its standard output and error into `outPath` and `errPath`; returns the process id, or -1.
    public static int Start(string exe, string args, string workdir, string outPath, string errPath) {
        PROCESS_INFORMATION pi;
        if (!Create(exe, args, workdir, outPath, errPath, out pi)) return -1;
        CloseHandle(pi.hThread);
        // Keep the process handle: once Start closed it, a detached child that exited was reaped immediately and
        // ExitCode/WaitForExit could no longer open it (the exit code of a finished FOREGROUND server was always -1).
        lock (held) { held[pi.dwProcessId] = pi.hProcess; }
        return pi.dwProcessId;
    }

    private static readonly System.Collections.Generic.Dictionary<int, IntPtr> held =
        new System.Collections.Generic.Dictionary<int, IntPtr>();

    /// Release the handle Start kept for `pid` (the process is done and its exit code has been read).
    public static void Forget(int pid) {
        lock (held) {
            IntPtr h;
            if (held.TryGetValue(pid, out h)) { CloseHandle(h); held.Remove(pid); }
        }
    }

    /// Run `exe` with `args` to completion, its standard output and error into the two paths; returns the exit code (or -1).
    public static int Run(string exe, string args, string workdir, string outPath, string errPath) {
        PROCESS_INFORMATION pi;
        if (!Create(exe, args, workdir, outPath, errPath, out pi)) return -1;
        CloseHandle(pi.hThread);
        WaitForSingleObject(pi.hProcess, 0xFFFFFFFF);
        uint code = 0;
        bool ok = GetExitCodeProcess(pi.hProcess, out code);
        CloseHandle(pi.hProcess);
        return ok ? (int)code : -1;
    }

    [DllImport("kernel32.dll", SetLastError = true)]
    private static extern bool GetExitCodeProcess(IntPtr process, out uint code);

    /// Wait up to `ms` for the process to exit; true when it did.
    public static bool WaitForExit(int pid, int ms) {
        IntPtr h;
        if (!held.TryGetValue(pid, out h) || h == IntPtr.Zero) {
            h = OpenProcess(SYNCHRONIZE, false, pid);   // a pid from the pid file, not started by this session
            if (h == IntPtr.Zero) return true;
            uint r = WaitForSingleObject(h, (uint)ms);
            CloseHandle(h);
            return r == 0;
        }
        return WaitForSingleObject(h, (uint)ms) == 0;
    }

    /// The exit code `pid` finished with, or -1 when it is unknown (still running, or gone).
    public static int ExitCode(int pid) {
        IntPtr h;
        bool own = false;
        if (!held.TryGetValue(pid, out h) || h == IntPtr.Zero) {
            h = OpenProcess(0x1000 /* PROCESS_QUERY_LIMITED_INFORMATION */, false, pid);
            own = true;
        }
        if (h == IntPtr.Zero) return -1;
        uint c;
        bool ok = GetExitCodeProcess(h, out c);
        if (own) CloseHandle(h);
        return ok ? (int)c : -1;
    }

    /// Send Ctrl+C to the console `pid` is attached to (the server handles it and exits cleanly); false if it has none.
    public static bool CtrlC(int pid) {
        FreeConsole();
        if (!AttachConsole((uint)pid)) return false;
        SetConsoleCtrlHandler(IntPtr.Zero, true);
        bool sent = GenerateConsoleCtrlEvent(0, 0);
        FreeConsole();
        return sent;
    }
}
'@
}

# The command line for CreateProcess: an argument with a space or a quote is wrapped, its quotes escaped.
function Join-Args([string[]]$Items) {
    return (($Items | ForEach-Object {
                if ($_ -match '[\s"]') { '"' + ($_ -replace '"', '\"') + '"' } else { $_ }
            }) -join ' ')
}
