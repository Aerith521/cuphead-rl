// -rlnosave on the game's command line: this game process never writes the save files.
// Extra training instances (Cuphead.exe -rlport 50556 -rlnosave, scripts/launch_games.ps1) all load the
// player's save slot; several processes writing the same %APPDATA%\Cuphead\*.sav could corrupt it.
// OnlineInterfaceSteam.SaveCloudData is the game's only save writer (the only OnlineInterface); it is
// skipped and its callback still reports success, so nothing in the game waits for a save that never comes.
// Loading saves is untouched.
using System;
using System.Reflection;
using BepInEx.Logging;
using HarmonyLib;

static class NoSave
{
    static ManualLogSource log;
    static int skipped;
    public static bool Active;

    public static void Install(Harmony h, ManualLogSource logger)
    {
        log = logger;
        try
        {
            MethodInfo m = AccessTools.Method(typeof(OnlineInterfaceSteam), "SaveCloudData");
            if (m == null) { log.LogError("[nosave] OnlineInterfaceSteam.SaveCloudData not found: saves are NOT blocked"); return; }
            h.Patch(m, new HarmonyMethod(typeof(NoSave), "Prefix"));
            Active = true;
            log.LogInfo("[nosave] this instance never writes save files (-rlnosave)");
        }
        catch (Exception e) { log.LogError("[nosave] failed, saves are NOT blocked: " + e); }
    }

    static bool Prefix(SaveCloudDataHandler handler)
    {
        skipped++;
        if (skipped <= 5 || skipped % 100 == 0) log.LogInfo("[nosave] skipped save #" + skipped);
        if (handler != null) handler(true);
        return false;  // the original never runs
    }
}
