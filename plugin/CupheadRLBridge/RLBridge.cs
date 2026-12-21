// Cuphead RL Bridge v0.3.13: turns a Cuphead boss fight into a lockstep RL environment.
//  - v0.3.13: same layout; CONFIG arg0 bit5 = Chaser in Saltbaker's last stage: the plugin switches player one to
//            the save slot's secondary weapon (slot 2: Chaser) with the game's own SwitchWeapon once that stage
//            runs and weapon input is allowed (WeaponSwitch.cs). Off by default and on every new connection.
//  - v0.3: RESET reloads whatever boss fight is loaded (Goopy if none was seen yet), can start at a
//    later boss stage (the game's own DealDamageToNextNamedState, player invincible while skipping)
//    and can override the player's HP; the observation gains stage, Chalice, solid and target blocks.
//  - v0.3.1: solids by layer, pillars as hazards, HP written to the stats fields, 10 s default settle
//  - v0.3.2: untagged enemy projectiles on the Projectile layer are hazards (Saltbaker's limes, which caused
//            a third of the stage-1 hits unseen); the player's own parry effect is no longer a pink hazard;
//            the hazard list is rebuilt every 4 frames instead of 15
//  - v0.3.3: runInBackground from the start (an unfocused game used to stall until a client connected);
//            parryable own shots (Crackshot EX) as hazard type 4; parry count and super meter used;
//            demo overlay of what the policy observes (F10, or CONFIG arg0 bit3), see Overlay.cs
//  - v0.3.4: fast resets: CONFIG arg0 bits 8-15 = k makes every frame of a RESET (reload, intro, stage
//            skips and their settle time) advance k/60 s of game time instead of 1/60, so the same game
//            time passes in k times fewer frames. Back to 1/60 s per frame before the first STEP.
//            0 or 1 = as before; older clients never set these bits.
//  - v0.3.6: the observation ends with the player's own collider box and an id per hazard (OBS_LEN 240)
//  - v0.3.7: then 4 floats of Saltbaker stage-2 turret damage (TurretStats.cs; OBS_LEN 244)
//  - v0.3.8: then 39 floats (SaltState.cs; OBS_LEN 283): the pit line (LevelPit, any level), the player's
//    transform y, the camera, and Saltbaker's attack timers, turret states, bouncer, pillar timer, heart
//  - v0.3.12: same layout; CMD_ENTER (9): from any menu (title, slot select, map) into the Saltbaker fight:
//            loads the slot select screen so the game reads its save files, picks save slot arg0 as the slot
//            menu does (SlotSelectScreen.EnterGame), sets difficulty arg1 (0 Simple, 1 Regular, 2 Expert),
//            loads the level and replies once the fight runs, like RESET. Refuses (STATUS_ERROR) when the game
//            reports the DLC as unavailable (DLCManager: Steam not running / not logged in); never bypasses it.
//  - v0.3.11: same layout; RESET arg0 bit8 = "live": the reset ends the moment the requested stage begins
//            (no settle after the last skip), so the player plays that stage's opening, e.g. Saltbaker's
//            floor collapsing at the start of the last stage. Stage = arg0 bits 0-7.
//  - v0.3.10: same layout; -rlnosave on the command line = this instance never writes save files
//            (NoSave.cs; for extra training instances that share the player's save slot).
//  - v0.3.9: same layout; finds the pit in boss fights (LevelPit.Instance is only set in platforming levels)
//  - v0.3.5: faster observations: colliders from one Physics2D query and a per-collider component cache
//            (StateReader); CONFIG arg0 bit4 = use the v0.3.4 path (to check both give the same numbers);
//            no per-frame camera array while rendering is off.
//    (Saltbaker's stage-2 transition takes ~7 s; skipping again earlier threw inside the game), skip
//    exceptions logged with their cause, and a RESET while a level is still loading waits for it.
//  - Listens on 127.0.0.1:50555 (override with the game's command line: -rlport 50556).
//  - While a client is connected, the game advances only when the client sends STEP/RESET,
//    every frame is exactly 1/60 s of game time (Time.captureFramerate) and frames are uncapped,
//    so the game runs as fast as the machine can simulate it.
//  - The game sets Application.targetFrameRate = 60 on its own; EnforceSettings undoes that every frame.
//  - CONFIG argf = speed (captureFramerate = 60*speed, timeScale = speed). Measured: speed > 1 gives
//    no extra throughput, so the default is 1 (timeScale untouched). 0 = plain real time.
//  - After CMD_USE_SHM the hot path runs over Windows shared memory (SharedMem.cs) instead of TCP:
//    loopback TCP costs ~2 ms per round trip on this machine.
//  - CONFIG arg0 bit2 = hide UI canvases while rendering is off (A/B test for engine overhead).
//  - CMD_HUMAN_STEP lets a person play while the client records (demonstrations for imitation learning).
//  - F9 (no client connected) reloads the current level; F10 toggles the demo overlay.
// Written in C# 5 so it builds with the csc.exe that ships with Windows (.NET Framework 4).
using System;
using System.Collections.Generic;
using System.IO;
using System.Net;
using System.Net.Sockets;
using System.Threading;
using BepInEx;
using HarmonyLib;
using UnityEngine;

[BepInPlugin("rl.cuphead.bridge", "Cuphead RL Bridge", "0.3.13")]
public class RLBridge : BaseUnityPlugin
{
    const int RESET_TIMEOUT_FRAMES = 1800;  // 30 s of game time to reload and get through the intro
    const int SKIP_TIMEOUT_FRAMES = 600;    // a stage skip that changes nothing for 10 s has failed
    const int DEFAULT_SETTLE_FRAMES = 600;
    const int ENTER_TIMEOUT_FRAMES = 7200;  // 2 min of game time from a menu to the slot data being loaded
    bool entering;            // CMD_ENTER: waiting for the save files before loading the fight
    int enterSlot, enterMode, enterFrames;
    bool enterAskedSlotScreen;  // wait 10 s after each stage change before the next skip

    int port = 50555;
    TcpListener listener;
    TcpClient client;
    NetworkStream stream;
    readonly byte[] inBuf = new byte[16];
    readonly byte[] outBuf = new byte[8 + 4 * (Proto.OBS_LEN + 1)];
    readonly float[] obsPlus = new float[Proto.OBS_LEN + 1];
    const int DIR_BITS = Proto.A_LEFT | Proto.A_RIGHT | Proto.A_UP | Proto.A_DOWN;
    bool humanMode;
    int humanButtons, humanDir;

    Harmony harmony;
    bool needCommand;
    int framesLeft;
    bool resetting;
    Level resetFrom;
    int resetFrames, resetAttempts;
    Type resetType;           // level class to reload; persists so a reset from a menu returns to it
    Scenes resetScene;
    bool haveResetScene;
    int resetStage, resetHp, settleFrames;
    bool resetLive;           // RESET arg0 bit8: hand over the moment the requested stage begins
    int resetSpeed = 1;       // game time per frame during a RESET, in 1/60 s (CONFIG arg0 bits 8-15)
    float resetRealT0;
    bool skipping, skipPending, skipFailed;
    int skipLastOrd, skipSettle, skipWait;

    bool renderOn = true, mute = true, hideUI;
    int fpsCap;
    readonly List<Camera> disabledCams = new List<Camera>();
    readonly List<Canvas> disabledCanvases = new List<Canvas>();
    SharedMem shm;
    bool useShm;
    int savedVSync, savedTargetFps;

    float speed = 1f;
    long steps, statFrames, statSteps;
    float statT0, statGameT0;
    readonly System.Diagnostics.Stopwatch swWait = new System.Diagnostics.Stopwatch();
    readonly System.Diagnostics.Stopwatch swBuild = new System.Diagnostics.Stopwatch();
    readonly System.Diagnostics.Stopwatch spin = new System.Diagnostics.Stopwatch();
    readonly HashSet<string> warned = new HashSet<string>();
    string lastScene = "";

    void OnGUI()
    {
        if (!renderOn || !Overlay.On) return;
        try { Overlay.Draw(client == null); }
        catch (Exception e) { Overlay.On = false; Logger.LogError("overlay failed, turned off: " + e); }
    }

    void Awake()
    {
        Application.runInBackground = true;  // keep running (and answering) when the window is not in front
        string[] a = Environment.GetCommandLineArgs();
        for (int i = 0; i + 1 < a.Length; i++)
            if (a[i] == "-rlport") int.TryParse(a[i + 1], out port);

        InputOverride.Log = Logger;
        harmony = new Harmony("rl.cuphead.bridge");
        if (Array.IndexOf(a, "-rlnosave") >= 0) NoSave.Install(harmony, Logger);  // before the game can save
        TurretStats.Install(harmony, Logger);
        try
        {
            listener = new TcpListener(IPAddress.Loopback, port);
            listener.Start();
            Logger.LogInfo("RL Bridge 0.3.12 listening on 127.0.0.1:" + port);
        }
        catch (Exception e) { Logger.LogError("listen failed: " + e); }
        try { shm = new SharedMem(port); Logger.LogInfo("shared memory ready: " + shm.Name); }
        catch (Exception e) { Logger.LogError("shared memory unavailable: " + e.Message); }
        gameObject.AddComponent<FrameStartProbe>();
        gameObject.AddComponent<FrameEndProbe>();
    }

    void Update()
    {
        if (Input.GetKeyDown(KeyCode.F10))
        {
            Overlay.On = !Overlay.On;
            Logger.LogInfo("[F10] overlay " + (Overlay.On ? "on" : "off"));
        }
        if (client == null)
        {
            if (Input.GetKeyDown(KeyCode.F9))
            {
                Logger.LogInfo("[F9] SceneLoader.ReloadLevel()");
                try { SceneLoader.ReloadLevel(); } catch (Exception e) { Logger.LogError("ReloadLevel failed: " + e); }
            }
            if (listener != null && listener.Pending()) Accept();
        }
        else if (!renderOn)
        {
            if (Camera.allCamerasCount > 0) DisableCameras();  // Camera.allCameras allocates an array
            if (hideUI && Time.frameCount % 30 == 0) DisableCanvases();  // FindObjectsOfType is costly
        }

        string scene = SceneLoader.SceneName ?? "";
        if (scene != lastScene) { Logger.LogInfo("[scene] " + lastScene + " -> " + scene); lastScene = scene; }
    }

    void LateUpdate()
    {
        if (client == null) return;
        EnforceSettings();
        StateReader.FrameSinceReset++;
        InputOverride.Prev = InputOverride.Cur;
        statFrames++;
        try
        {
            if (entering) EnterTick();
            if (resetting)
            {
                resetFrames++;
                if (ResetTick())
                {
                    FinishReset();
                    SendObs(Proto.STATUS_OK);
                    needCommand = true;
                }
                else if (!skipping && resetFrames > RESET_TIMEOUT_FRAMES)
                {
                    if (++resetAttempts > 3) { resetting = false; SendObs(Proto.STATUS_ERROR); needCommand = true; }
                    else { Logger.LogWarning("reset timed out, retrying"); StartReset(); }
                }
            }
            else if (framesLeft > 0)
            {
                if (humanMode)
                {
                    // Buttons: pressed on any frame of the step (a tap can be shorter than a step).
                    // Direction: as held on the last frame.
                    int hm = InputOverride.ReadHuman(PlayerManager.GetPlayerInput(PlayerId.PlayerOne));
                    humanButtons |= hm & ~DIR_BITS;
                    humanDir = hm & DIR_BITS;
                }
                framesLeft--;
                if (framesLeft == 0) { SendObs(Proto.STATUS_OK, humanMode); needCommand = true; }
            }
            // after the reply: the observation sent is the frame the game simulated; the switch shows from the next one
            if (!resetting && !entering) WeaponSwitch.Tick(Level.Current, Logger);
            if (needCommand) Serve();
        }
        catch (Exception e) { Release(e.GetType().Name + ": " + e.Message); }
        // a reset that started or ended this frame changes the next frame's game time (fast resets)
        if (client != null && Time.captureFramerate != WantCapture()) Time.captureFramerate = WantCapture();
    }

    // Blocks the main thread until a command that advances the game arrives.
    void Serve()
    {
        while (true)
        {
            swWait.Start();
            if (useShm) WaitShm(); else ReadFully(inBuf, 16);
            swWait.Stop();
            int cmd = BitConverter.ToInt32(inBuf, 0);
            int a0 = BitConverter.ToInt32(inBuf, 4);
            int a1 = BitConverter.ToInt32(inBuf, 8);
            float af = BitConverter.ToSingle(inBuf, 12);
            switch (cmd)
            {
                case Proto.CMD_HUMAN_STEP:
                    InputOverride.Active = false;  // keyboard/gamepad drive the game; STEP/RESET take over again
                    humanMode = true;
                    humanButtons = humanDir = 0;
                    framesLeft = Math.Max(1, a1);
                    needCommand = false;
                    steps++;
                    LogStats();
                    return;
                case Proto.CMD_STEP:
                    humanMode = false;
                    EnsureControl();
                    InputOverride.Cur = a0;
                    framesLeft = Math.Max(1, a1);
                    needCommand = false;
                    steps++;
                    LogStats();
                    return;
                case Proto.CMD_RESET:
                    humanMode = false;
                    EnsureControl();
                    resetAttempts = 0;
                    resetStage = Math.Max(0, a0 & 0xFF);
                    resetLive = (a0 & 0x100) != 0;
                    resetHp = Math.Max(0, a1);
                    settleFrames = af > 0f ? Mathf.RoundToInt(af * 60f) : DEFAULT_SETTLE_FRAMES;
                    StartReset();
                    needCommand = false;
                    return;
                case Proto.CMD_ENTER:
                    humanMode = false;
                    if (Level.Current is SaltbakerLevel && Level.Current.Started && !Level.Current.Ending)
                    {
                        Logger.LogInfo("[enter] already in the Saltbaker fight");
                        SendObs(Proto.STATUS_OK);
                        break;
                    }
                    enterSlot = Mathf.Clamp(a0, 0, 2);
                    enterMode = Mathf.Clamp(a1, 0, 2);
                    enterFrames = 0;
                    enterAskedSlotScreen = false;
                    entering = true;
                    Logger.LogInfo("[enter] save slot " + enterSlot + ", difficulty " + (Level.Mode)enterMode + ", from " + SceneLoader.SceneName);
                    needCommand = false;
                    return;
                case Proto.CMD_CONFIG:
                    renderOn = (a0 & 1) != 0;
                    mute = (a0 & 2) != 0;
                    hideUI = (a0 & 4) != 0;
                    Overlay.On = (a0 & 8) != 0;
                    StateReader.Legacy = (a0 & 16) != 0;
                    WeaponSwitch.ChaserStage4 = (a0 & 32) != 0;
                    resetSpeed = Mathf.Clamp((a0 >> 8) & 0xFF, 1, 10);
                    fpsCap = a1;
                    if (af >= 0f) speed = af;
                    ApplySettings();
                    Logger.LogInfo("config: render=" + renderOn + " mute=" + mute + " fpsCap=" + fpsCap + " speed=" + speed + " hideUI=" + hideUI + " resetSpeed=" + resetSpeed + (StateReader.Legacy ? " legacyReader" : "") + (WeaponSwitch.ChaserStage4 ? " chaserStage4" : "") + " | " + SettingsString());
                    SendObs(Proto.STATUS_OK);
                    break;
                case Proto.CMD_OBSERVE:
                    SendObs(Proto.STATUS_OK);
                    break;
                case Proto.CMD_DUMP:
                    if (a0 > 0) StateReader.DumpAudit(Logger, a0); else StateReader.DumpColliders(Logger);
                    SendObs(Proto.STATUS_OK);
                    break;
                case Proto.CMD_USE_SHM:
                    // Answer over TCP, then switch; the client opens the mapping after this reply.
                    if (shm == null) { SendObs(Proto.STATUS_ERROR); break; }
                    shm.Sync();  // before replying: the client may write its first request right after
                    SendObs(Proto.STATUS_OK);
                    useShm = true;
                    Logger.LogInfo("client switched to shared memory " + shm.Name);
                    break;
                case Proto.CMD_RELEASE:
                    SendObs(Proto.STATUS_OK);
                    Release("client request");
                    return;
                default:
                    Logger.LogWarning("unknown command " + cmd);
                    SendObs(Proto.STATUS_ERROR);
                    break;
            }
        }
    }

    void EnsureControl()
    {
        if (InputOverride.Active) return;
        Rewired.Player target = PlayerManager.GetPlayerInput(PlayerId.PlayerOne);
        if (target == null) throw new InvalidOperationException("player one input not found");
        InputOverride.Install(harmony, target.GetType());
        InputOverride.Target = target;
        InputOverride.Cur = InputOverride.Prev = 0;
        InputOverride.Active = true;
        Logger.LogInfo("agent took control of player one");
    }

    // CMD_ENTER, once per frame until the fight's reset has started (or it fails).
    void EnterTick()
    {
        enterFrames++;
        if (enterFrames > ENTER_TIMEOUT_FRAMES)
        {
            entering = false;
            Logger.LogError("[enter] the save files were not loaded within " + ENTER_TIMEOUT_FRAMES + " frames (scene " + SceneLoader.SceneName + ")");
            SendObs(Proto.STATUS_ERROR);
            needCommand = true;
            return;
        }
        if (SceneLoader.CurrentlyLoading) return;
        if (!PlayerData.Initialized)
        {
            // The slot select screen's Start() calls PlayerData.Init, which reads %APPDATA%\Cuphead\*.sav
            if (!enterAskedSlotScreen && (SceneLoader.SceneName ?? "") != "scene_slot_select")
            {
                Logger.LogInfo("[enter] loading the slot select screen to read the save files");
                SceneLoader.LoadScene(Scenes.scene_slot_select, SceneLoader.Transition.Fade, SceneLoader.Transition.Fade, SceneLoader.Icon.None, null);
            }
            enterAskedSlotScreen = true;
            return;
        }
        entering = false;
        DLCManager.RefreshDLC();
        if (!DLCManager.DLCEnabled())
        {
            Logger.LogError("[enter] the game reports the DLC as unavailable (Steam not running or not logged in?): Saltbaker is DLC");
            SendObs(Proto.STATUS_ERROR);
            needCommand = true;
            return;
        }
        // what SlotSelectScreen.EnterGame does for a slot that is not empty, then the level instead of the map
        PlayerData.CurrentSaveFileIndex = enterSlot;
        PlayerManager.player1IsMugman = PlayerData.GetDataForSlot(enterSlot).isPlayer1Mugman;
        Level.ResetPreviousLevelInfo();
        PlayerData.inGame = true;
        Level.SetCurrentMode((Level.Mode)enterMode);
        resetScene = Scenes.scene_level_saltbaker;
        resetType = typeof(SaltbakerLevel);
        haveResetScene = true;
        Logger.LogInfo("[enter] save data loaded after " + enterFrames + " frames; loading the Saltbaker fight");
        EnsureControl();
        resetAttempts = 0;
        resetStage = 0;
        resetLive = false;
        resetHp = 0;
        settleFrames = DEFAULT_SETTLE_FRAMES;
        StartReset();  // no level is loaded: loads resetScene and replies once the fight runs
    }

    void StartReset()
    {
        resetting = true;
        resetFrames = 0;
        resetRealT0 = Time.realtimeSinceStartup;
        skipping = skipPending = skipFailed = false;
        InputOverride.Cur = 0;
        StateReader.SetInvincible(false);
        resetFrom = Level.Current;
        if (resetFrom != null)
        {
            resetType = resetFrom.GetType();
            resetScene = resetFrom.CurrentScene;
            haveResetScene = true;
            SceneLoader.ReloadLevel();
        }
        else if (!haveResetScene && (SceneLoader.SceneName ?? "").StartsWith("scene_level_"))
        {
            // A level scene is loading but its Level object is not up yet: wait for it instead of
            // switching to Goopy (v0.3.0 did, and the reset only succeeded on the retry).
            resetType = null;
            Logger.LogInfo("[reset] waiting for " + SceneLoader.SceneName + " to finish loading");
            return;
        }
        else
        {
            if (!haveResetScene) { resetScene = Scenes.scene_level_slime; resetType = typeof(SlimeLevel); haveResetScene = true; }
            SceneLoader.LoadScene(resetScene, SceneLoader.Transition.Fade, SceneLoader.Transition.Fade, SceneLoader.Icon.None, null);
        }
        Logger.LogInfo("[reset] " + resetScene + " stage=" + resetStage + " hp=" + resetHp + " settle=" + settleFrames + "f speed=" + resetSpeed + (resetLive ? " live" : ""));
    }

    bool ResetDone()
    {
        if (SceneLoader.CurrentlyLoading) return false;
        Level l = Level.Current;
        if (l == null || ReferenceEquals(l, resetFrom)) return false;
        if (resetType != null && l.GetType() != resetType) return false;
        if (!l.Started || l.Ending) return false;
        return PlayerManager.GetPlayer(PlayerId.PlayerOne) != null;
    }

    // True once the fight runs at the requested stage. Skips one named stage at a time and lets each
    // transition play out (settleFrames) before the next skip; the player is invincible meanwhile.
    bool ResetTick()
    {
        if (!skipping)
        {
            if (!ResetDone()) return false;
            if (resetStage <= 0) return true;
            skipping = true;
            skipPending = false;
            skipLastOrd = StateReader.StageOrd(Level.Current);
            skipSettle = 0;
            StateReader.SetInvincible(true);
        }
        Level l = Level.Current;
        if (l == null || l.Ending) { skipFailed = true; return true; }
        int ord = StateReader.StageOrd(l);
        if (ord != skipLastOrd)
        {
            Logger.LogInfo("[reset] stage " + skipLastOrd + " -> " + ord + " after " + skipWait + " frames");
            skipLastOrd = ord;
            skipPending = false;
            skipSettle = (settleFrames + resetSpeed - 1) / resetSpeed;  // the same game time in fewer frames
            if (resetLive && ord >= resetStage) skipSettle = 0;  // the player plays the transition itself
        }
        if (skipSettle > 0) { skipSettle--; return false; }
        if (ord < 0) { Logger.LogWarning("[reset] this level has no readable boss stages, cannot skip"); skipFailed = true; return true; }
        if (ord >= resetStage) return true;
        if (!skipPending)
        {
            skipPending = true;
            skipWait = 0;
            try
            {
                if (!StateReader.SkipStage(l)) { skipFailed = true; return true; }
            }
            catch (System.Reflection.TargetInvocationException e)
            {
                // The game threw inside its own skip. The stage may still have changed (v0.3.0 saw it
                // change after such an error), so keep waiting for the change or the timeout.
                Exception inner = e.InnerException ?? e;
                Logger.LogWarning("[reset] skip from stage " + ord + " threw " + inner.GetType().Name + ": " + inner.Message +
                                  "\n" + inner.StackTrace);
            }
            return false;
        }
        if (++skipWait > SKIP_TIMEOUT_FRAMES / resetSpeed)
        {
            Logger.LogWarning("[reset] skipping from stage " + ord + " changed nothing in " + SKIP_TIMEOUT_FRAMES / resetSpeed + " frames");
            skipFailed = true;
            return true;
        }
        return false;
    }

    void FinishReset()
    {
        resetting = false;
        skipping = false;
        StateReader.SetInvincible(false);
        if (resetHp > 0 && !StateReader.SetPlayerHealth(resetHp)) Logger.LogWarning("[reset] could not set player HP");
        StateReader.SkipFailed = skipFailed;
        Logger.LogInfo("[reset] done in " + resetFrames + " frames, " +
                       Mathf.RoundToInt((Time.realtimeSinceStartup - resetRealT0) * 1000f) + " ms" + (skipFailed ? " (skip failed)" : ""));
        StateReader.FrameSinceReset = 0;
        InputOverride.Target = PlayerManager.GetPlayerInput(PlayerId.PlayerOne);
    }

    void Accept()
    {
        client = listener.AcceptTcpClient();
        client.NoDelay = true;
        client.ReceiveTimeout = 120000;  // a stalled trainer releases the game after 2 minutes
        client.SendTimeout = 10000;
        stream = client.GetStream();
        savedVSync = QualitySettings.vSyncCount;
        savedTargetFps = Application.targetFrameRate;
        string before = SettingsString();
        Application.runInBackground = true;
        renderOn = true; mute = true; hideUI = false; fpsCap = 0; speed = 1f; resetSpeed = 1;  // settings never leak between connections
        StateReader.Legacy = false;
        WeaponSwitch.OnConnect();
        useShm = false;
        humanMode = false;
        StateReader.SetInvincible(false);
        FrameProfiler.Reset();
        ApplySettings();
        needCommand = true;
        framesLeft = 0;
        resetting = false;
        steps = 0; statFrames = 0; statSteps = 0;
        statT0 = Time.realtimeSinceStartup; statGameT0 = Time.time;
        swWait.Reset(); swBuild.Reset();
        Logger.LogInfo("client connected | before: " + before + " | now: " + SettingsString());
    }

    int WantCapture()
    {
        if (speed <= 0f) return 0;
        int c = Mathf.RoundToInt(60f * speed);
        return resetting && resetSpeed > 1 ? Math.Max(1, c / resetSpeed) : c;  // fast reset: k/60 s per frame
    }
    float WantTimeScale() { return speed > 0f ? speed : 1f; }
    int WantTargetFps() { return fpsCap > 0 ? fpsCap : -1; }

    void ApplySettings()
    {
        Time.captureFramerate = WantCapture();
        Time.timeScale = WantTimeScale();
        QualitySettings.vSyncCount = 0;
        Application.targetFrameRate = WantTargetFps();
        AudioListener.volume = mute ? 0f : 1f;
        if (renderOn) EnableCameras(); else DisableCameras();
        if (renderOn || !hideUI) EnableCanvases(); else DisableCanvases();
    }

    void Release(string why)
    {
        Logger.LogInfo("released control: " + why);
        InputOverride.Active = false;
        InputOverride.Cur = InputOverride.Prev = 0;
        StateReader.SetInvincible(false);
        try { if (client != null) client.Close(); } catch { }
        client = null;
        stream = null;
        useShm = false;
        humanMode = false;
        needCommand = false;
        framesLeft = 0;
        resetting = false;
        Time.captureFramerate = 0;
        Time.timeScale = 1f;
        QualitySettings.vSyncCount = savedVSync;
        Application.targetFrameRate = savedTargetFps;
        AudioListener.volume = 1f;
        EnableCameras();
        EnableCanvases();
    }

    // The game may re-apply its own video settings (e.g. on scene load); put ours back and say so once.
    void EnforceSettings()
    {
        if (QualitySettings.vSyncCount != 0) { Warn("vsync", "game set vSyncCount=" + QualitySettings.vSyncCount); QualitySettings.vSyncCount = 0; }
        if (Application.targetFrameRate != WantTargetFps()) { Warn("fps", "game set targetFrameRate=" + Application.targetFrameRate); Application.targetFrameRate = WantTargetFps(); }
        if (Time.captureFramerate != WantCapture()) { Warn("capture", "game set captureFramerate=" + Time.captureFramerate); Time.captureFramerate = WantCapture(); }
        // Only undo a reset to 1; other values (0, slow motion) are the game's own effects.
        if (speed > 0f && Time.timeScale == 1f && WantTimeScale() != 1f) { Warn("timescale", "game reset timeScale to 1"); Time.timeScale = WantTimeScale(); }
    }

    void Warn(string key, string msg)
    {
        if (warned.Add(key)) Logger.LogWarning("[settings] " + msg + " (overriding; logged once)");
    }

    string SettingsString()
    {
        return string.Format("vSync={0} targetFps={1} capture={2} timeScale={3} refresh={4}Hz fullscreen={5} res={6}x{7}",
            QualitySettings.vSyncCount, Application.targetFrameRate, Time.captureFramerate, Time.timeScale,
            Screen.currentResolution.refreshRate, Screen.fullScreen, Screen.width, Screen.height);
    }

    void SendObs(int status) { SendObs(status, false); }

    void SendObs(int status, bool withHuman)
    {
        swBuild.Start();
        float[] o = StateReader.Build();
        if (withHuman)
        {
            Array.Copy(o, obsPlus, o.Length);
            obsPlus[o.Length] = humanButtons | humanDir;
            o = obsPlus;
        }
        swBuild.Stop();
        if (useShm) { shm.WriteResponse(status, o); return; }
        Buffer.BlockCopy(BitConverter.GetBytes(status), 0, outBuf, 0, 4);
        Buffer.BlockCopy(BitConverter.GetBytes(o.Length), 0, outBuf, 4, 4);
        Buffer.BlockCopy(o, 0, outBuf, 8, o.Length * 4);
        stream.Write(outBuf, 0, 8 + o.Length * 4);
    }

    void ReadFully(byte[] buf, int n)
    {
        // Busy-poll first: a blocking read in this old Mono runtime adds ~2 ms per call.
        // The main thread has nothing else to do while it waits, so spinning costs nothing extra.
        Socket sock = client.Client;
        if (sock.Available < n)
        {
            spin.Reset(); spin.Start();
            while (sock.Available < n && spin.ElapsedMilliseconds < 20) System.Threading.Thread.SpinWait(50);
            spin.Stop();
        }
        int got = 0;
        while (got < n)
        {
            int r = stream.Read(buf, got, n - got);
            if (r <= 0) throw new IOException("client disconnected");
            got += r;
        }
    }

    // Spin on the shared-memory request counter; back off when the trainer is busy for a while
    // (e.g. a PPO update) and keep checking that the TCP connection is still alive.
    void WaitShm()
    {
        long t0 = System.Diagnostics.Stopwatch.GetTimestamp();
        int spins = 0;
        while (!shm.HasRequest())
        {
            spins++;
            if (spins < 20000) { Thread.SpinWait(20); continue; }
            Thread.Sleep(spins < 40000 ? 0 : 1);
            if ((spins & 255) == 0)
            {
                Socket s = client.Client;
                if (s.Poll(0, SelectMode.SelectRead) && s.Available == 0) throw new IOException("client disconnected");
                double waited = (System.Diagnostics.Stopwatch.GetTimestamp() - t0) / (double)System.Diagnostics.Stopwatch.Frequency;
                if (waited > 120.0) throw new IOException("no command for 120 s");
            }
        }
        shm.ReadRequest(inBuf);
    }

    void DisableCanvases()
    {
        Canvas[] cs = UnityEngine.Object.FindObjectsOfType<Canvas>();
        for (int i = 0; i < cs.Length; i++) if (cs[i].enabled) { cs[i].enabled = false; disabledCanvases.Add(cs[i]); }
    }

    void EnableCanvases()
    {
        for (int i = 0; i < disabledCanvases.Count; i++) if (disabledCanvases[i] != null) disabledCanvases[i].enabled = true;
        disabledCanvases.Clear();
    }

    void DisableCameras()
    {
        Camera[] cams = Camera.allCameras;  // enabled cameras only
        for (int i = 0; i < cams.Length; i++) { cams[i].enabled = false; disabledCams.Add(cams[i]); }
    }

    void EnableCameras()
    {
        for (int i = 0; i < disabledCams.Count; i++) if (disabledCams[i] != null) disabledCams[i].enabled = true;
        disabledCams.Clear();
    }

    void LogStats()
    {
        statSteps++;
        if (steps % 500 != 0) return;
        float dt = Time.realtimeSinceStartup - statT0;
        if (dt <= 0f) return;
        float fps = statFrames / dt;
        float gameRate = (Time.time - statGameT0) / dt;
        double waitMs = swWait.Elapsed.TotalMilliseconds, buildMs = swBuild.Elapsed.TotalMilliseconds;
        long nf = Math.Max(1, FrameProfiler.Frames);
        double frameMs = FrameProfiler.Ms(FrameProfiler.FrameTicks) / nf;
        double scriptsInclMs = FrameProfiler.Ms(FrameProfiler.ScriptTicks) / nf;
        double gameScriptsMs = scriptsInclMs - (waitMs + buildMs) / nf;
        Logger.LogInfo(string.Format(
            "[stats] steps={0} frames/s={1:F0} game-s/real-s={2:F2} | per step: wait-python={3:F2}ms build-obs={4:F2}ms | " +
            "per frame: total={5:F2}ms game-scripts={6:F2}ms engine+physics+render={7:F2}ms | shm={8} render={9} hideUI={10} | {11}",
            steps, fps, gameRate, waitMs / statSteps, buildMs / statSteps,
            frameMs, gameScriptsMs, frameMs - scriptsInclMs, useShm, renderOn, hideUI, SettingsString()));
        FrameProfiler.Reset();
        statFrames = 0; statSteps = 0;
        statT0 = Time.realtimeSinceStartup; statGameT0 = Time.time;
        swWait.Reset(); swBuild.Reset();
    }
}
