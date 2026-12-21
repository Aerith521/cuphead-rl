// v0.3.13: CONFIG arg0 bit5 = in Saltbaker's last stage (named stage ordinal 3) player one fights with the
// loadout's secondary weapon (save slot 2: Chaser) instead of the primary (Crackshot).
// How the game switches (IL of LevelPlayerWeaponManager):
//   FixedUpdate: if player.levelStarted and allowInput -> HandleWeaponSwitch()
//   HandleWeaponSwitch: on the switch button (CupheadButton 5) -> SwitchWeapon(current == primary ? secondary : primary)
//   SwitchWeapon(w): ends the old weapon's basic and EX fire, sets currentWeapon, raises OnWeaponChangeEvent,
//                    restarts basic fire if shoot is held.
// So this calls SwitchWeapon(secondary) under the same conditions the button needs, once per frame until the
// current weapon is the secondary one. A reload starts the fight with the primary weapon again (LevelInit), so
// stages 1-3 keep Crackshot. Off unless a client sets the bit; never on between connections.
using System;
using System.Reflection;
using BepInEx.Logging;
using HarmonyLib;

public static class WeaponSwitch
{
    public static bool ChaserStage4;
    public static int Switches;          // successful switches since the client connected
    const int NONE = 2147483647;         // Weapon.None
    const int LAST_STAGE = 3;            // Saltbaker's named stages 0..3
    const int WAIT_WARN_FRAMES = 600;    // 10 s in the last stage without being able to switch

    static FieldInfo fCurrent, fAllowInput;
    static MethodInfo mSwitch;
    static bool ready, broken;
    static Level waitLevel;
    static int waitFrames;
    static bool warnedLevel, warnedNone;

    public static void OnConnect()
    {
        ChaserStage4 = false;
        Switches = 0;
        waitLevel = null;
        waitFrames = 0;
    }

    static bool Init(ManualLogSource log)
    {
        if (ready || broken) return ready;
        Type t = typeof(LevelPlayerWeaponManager);
        fCurrent = AccessTools.Field(t, "currentWeapon");
        fAllowInput = AccessTools.Field(t, "allowInput");
        mSwitch = AccessTools.Method(t, "SwitchWeapon", new[] { typeof(Weapon) });
        if (fCurrent == null || fAllowInput == null || mSwitch == null)
        {
            broken = true;
            log.LogError("[weapon] LevelPlayerWeaponManager.currentWeapon / allowInput / SwitchWeapon(Weapon) not found: no switching");
            return false;
        }
        ready = true;
        return true;
    }

    // Once per frame while a client is connected and no reset or menu entry is running. Never throws: an error
    // turns switching off (logged) instead of dropping the client.
    public static void Tick(Level lvl, ManualLogSource log)
    {
        if (!ChaserStage4 || broken) return;
        try { TickInner(lvl, log); }
        catch (Exception e) { broken = true; log.LogError("[weapon] switching turned off after an error: " + e); }
    }

    static void TickInner(Level lvl, ManualLogSource log)
    {
        if (!ChaserStage4 || !(lvl is SaltbakerLevel) || !lvl.Started || lvl.Ending) return;
        if (StateReader.StageOrd(lvl) != LAST_STAGE) return;
        LevelPlayerController lp = PlayerManager.GetPlayer(PlayerId.PlayerOne) as LevelPlayerController;
        if (lp == null || lp.IsDead || !Init(log)) return;
        LevelPlayerWeaponManager wm = lp.weaponManager;
        if (wm == null) return;
        Weapon want = PlayerData.Data.Loadouts.GetPlayerLoadout(PlayerId.PlayerOne).secondaryWeapon;
        if ((int)want == NONE)
        {
            if (!warnedNone) { warnedNone = true; log.LogWarning("[weapon] the save slot has no secondary weapon: nothing to switch to"); }
            return;
        }
        Weapon cur = (Weapon)fCurrent.GetValue(wm);
        if (cur == want) return;

        if (!ReferenceEquals(waitLevel, lvl)) { waitLevel = lvl; waitFrames = 0; warnedLevel = false; }
        if (!lp.levelStarted || !(bool)fAllowInput.GetValue(wm))
        {
            if (++waitFrames == WAIT_WARN_FRAMES && !warnedLevel)
            {
                warnedLevel = true;
                log.LogWarning("[weapon] " + WAIT_WARN_FRAMES + " frames in the last stage and the weapon input is still locked");
            }
            return;
        }
        mSwitch.Invoke(wm, new object[] { want });
        Switches++;
        if (Switches <= 3 || Switches % 1000 == 0)
            log.LogInfo("[weapon] last stage: " + cur + " -> " + fCurrent.GetValue(wm) + " after " + waitFrames +
                        " locked frames (switch #" + Switches + " since connect)");
    }
}
