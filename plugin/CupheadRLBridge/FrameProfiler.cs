// Splits each frame into "game scripts" (first Update .. last LateUpdate) and the rest
// (physics, animation sampling, rendering, present, engine overhead), so we know what limits fps.
using System.Diagnostics;
using UnityEngine;

public static class FrameProfiler
{
    public static long FrameTicks, ScriptTicks, Frames;
    static long frameStart, lastFrameStart;

    public static void Reset() { FrameTicks = ScriptTicks = Frames = 0; lastFrameStart = 0; }

    public static void OnFrameStart()
    {
        long now = Stopwatch.GetTimestamp();
        if (lastFrameStart != 0) { FrameTicks += now - lastFrameStart; Frames++; }
        lastFrameStart = now;
        frameStart = now;
    }

    public static void OnFrameScriptsEnd()
    {
        ScriptTicks += Stopwatch.GetTimestamp() - frameStart;
    }

    public static double Ms(long ticks) { return ticks * 1000.0 / Stopwatch.Frequency; }
}

[DefaultExecutionOrder(-32000)]
public class FrameStartProbe : MonoBehaviour
{
    void Update() { FrameProfiler.OnFrameStart(); }
}

[DefaultExecutionOrder(32000)]
public class FrameEndProbe : MonoBehaviour
{
    void LateUpdate() { FrameProfiler.OnFrameScriptsEnd(); }
}
