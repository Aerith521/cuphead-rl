// Windows named shared memory channel. On this machine a loopback TCP round trip costs ~2 ms,
// a shared-memory flag handshake costs microseconds. TCP stays open to detect disconnects.
//
// Layout (bytes, little-endian), name "CupheadRL_<port>":
//   0  int32 magic (0x52434850 'PHCR')
//   4  int32 reqSeq   - written by Python after it has written the request
//   8  int32 respSeq  - written by the plugin after it has written the response (= reqSeq answered)
//   16 request: int32 cmd, int32 arg0, int32 arg1, float32 argf
//   32 response: int32 status, int32 n, float32[n]
using System;
using System.Runtime.InteropServices;
using System.Threading;

public class SharedMem
{
    public const int MAGIC = 0x52434850;
    public const int OFF_REQSEQ = 4, OFF_RESPSEQ = 8, OFF_REQ = 16, OFF_RESP = 32;
    public const int SIZE = 32 + 8 + 4 * 1024;

    [DllImport("kernel32.dll", SetLastError = true, CharSet = CharSet.Unicode)]
    static extern IntPtr CreateFileMapping(IntPtr hFile, IntPtr attrs, uint protect, uint sizeHigh, uint sizeLow, string name);

    [DllImport("kernel32.dll", SetLastError = true)]
    static extern IntPtr MapViewOfFile(IntPtr hMap, uint access, uint offHigh, uint offLow, UIntPtr bytes);

    const uint PAGE_READWRITE = 0x04;
    const uint FILE_MAP_ALL_ACCESS = 0xF001F;

    readonly IntPtr view;
    public readonly string Name;
    int lastSeq;

    public SharedMem(int port)
    {
        Name = "CupheadRL_" + port;
        IntPtr h = CreateFileMapping(new IntPtr(-1), IntPtr.Zero, PAGE_READWRITE, 0, (uint)SIZE, Name);
        if (h == IntPtr.Zero) throw new Exception("CreateFileMapping failed, error " + Marshal.GetLastWin32Error());
        view = MapViewOfFile(h, FILE_MAP_ALL_ACCESS, 0, 0, new UIntPtr((uint)SIZE));
        if (view == IntPtr.Zero) throw new Exception("MapViewOfFile failed, error " + Marshal.GetLastWin32Error());
        Marshal.WriteInt32(view, 0, MAGIC);
    }

    IntPtr At(int off) { return new IntPtr(view.ToInt64() + off); }

    // Call when switching a client to shared memory: requests already in the buffer are old.
    public void Sync() { lastSeq = Marshal.ReadInt32(view, OFF_REQSEQ); }

    public bool HasRequest() { return Marshal.ReadInt32(view, OFF_REQSEQ) != lastSeq; }

    public void ReadRequest(byte[] dst)
    {
        lastSeq = Marshal.ReadInt32(view, OFF_REQSEQ);
        Thread.MemoryBarrier();
        Marshal.Copy(At(OFF_REQ), dst, 0, 16);
    }

    public void WriteResponse(int status, float[] obs)
    {
        Marshal.WriteInt32(view, OFF_RESP, status);
        Marshal.WriteInt32(view, OFF_RESP + 4, obs.Length);
        Marshal.Copy(obs, 0, At(OFF_RESP + 8), obs.Length);
        Thread.MemoryBarrier();
        Marshal.WriteInt32(view, OFF_RESPSEQ, lastSeq);
    }
}
