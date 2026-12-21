using System;
using System.Reflection;
using HarmonyLib;
using UnityEngine;

// Plugin 0.3.8: the parts of a fight that are no hazard, solid or target box (obs SALT0.., see Proto.cs).
//   Any level: the pit. LevelPit (parented to the level camera at local y -500) knocks the player up and
//   hurts them when their transform y drops below its line (its y + extraOffset); it is no damage dealer,
//   so it never showed up as a hazard: 38% of the hits in Saltbaker's stage 4 were pit falls. Also the
//   player's transform y (the pit compares that, not the collider) and the camera position.
//   Saltbaker: the boss's attack timers and turret order, each turret's state, the stage-3 bouncer, the
//   stage-4 pillar timer and the dark heart's motion, the level's stage-4 scroll.
static class SaltState
{
    const int MAX_TURRETS = 4;
    static readonly FieldInfo fPitExtra = AccessTools.Field(typeof(LevelPit), "extraOffset");
    static readonly PropertyInfo pPit = AccessTools.Property(typeof(LevelPit), "Instance");

    static readonly FieldInfo fBoss = AccessTools.Field(typeof(SaltbakerLevel), "saltbaker");
    static readonly FieldInfo fBouncer = AccessTools.Field(typeof(SaltbakerLevel), "saltbakerBouncer");
    static readonly FieldInfo fPillar = AccessTools.Field(typeof(SaltbakerLevel), "saltbakerPillarHandler");
    static readonly FieldInfo fYScroll = AccessTools.Field(typeof(SaltbakerLevel), "yScrollPos");
    static readonly FieldInfo fCrack = AccessTools.Field(typeof(SaltbakerLevel), "crackOn");

    static readonly FieldInfo fNextAttack = AccessTools.Field(typeof(SaltbakerLevelSaltbaker), "timeToNextAttack");
    static readonly FieldInfo fTurrets = AccessTools.Field(typeof(SaltbakerLevelSaltbaker), "turrets");
    static readonly FieldInfo fTurretIndex = AccessTools.Field(typeof(SaltbakerLevelSaltbaker), "turretIndex");
    static readonly FieldInfo fTurretDir = AccessTools.Field(typeof(SaltbakerLevelSaltbaker), "turretFiringDir");
    static readonly FieldInfo fOnLeft = AccessTools.Field(typeof(SaltbakerLevelSaltbaker), "onLeft");
    static readonly FieldInfo fPhaseTwo = AccessTools.Field(typeof(SaltbakerLevelSaltbaker), "phaseTwoStarted");
    static readonly FieldInfo fHpPred = AccessTools.Field(typeof(SaltbakerLevelSaltbaker), "phaseTwoHPPrediction");

    static readonly PropertyInfo pTurretOn = AccessTools.Property(typeof(SaltbakerLevelFeistTurret), "IsActivated");
    static readonly FieldInfo fTurretHealth = AccessTools.Field(typeof(SaltbakerLevelFeistTurret), "health");
    static readonly FieldInfo fTurretPink = AccessTools.Field(typeof(SaltbakerLevelFeistTurret), "shootPink");
    static readonly FieldInfo fTurretSlot = AccessTools.Field(typeof(SaltbakerLevelFeistTurret), "index");

    static readonly FieldInfo fBouncerDead = AccessTools.Field(typeof(SaltbakerLevelBouncer), "isDead");
    static readonly FieldInfo fPhaseTimer = AccessTools.Field(typeof(SaltbakerLevelPillarHandler), "phaseTimer");
    static readonly FieldInfo fSuppress = AccessTools.Field(typeof(SaltbakerLevelPillarHandler), "suppressCenterPlatforms");
    static readonly FieldInfo fHeart = AccessTools.Field(typeof(SaltbakerLevelPillarHandler), "darkHeart");
    static readonly FieldInfo fHeartSpeed = AccessTools.Field(typeof(SaltbakerLevelHeart), "speed");
    static readonly FieldInfo fHeartDir = AccessTools.Field(typeof(SaltbakerLevelHeart), "dir");
    static readonly FieldInfo fHeartMoving = AccessTools.Field(typeof(SaltbakerLevelHeart), "isMoving");

    // LevelPit.Instance is only set in platforming levels; in a boss fight the pit is still there and
    // works on its own (FixedUpdate -> CheckPlayer), so look it up once per level (retry every second).
    static LevelPit pitCache;
    static object pitLevel;
    static int pitSearchFrame = -1000;

    static LevelPit FindPit()
    {
        LevelPit pit = pPit == null ? null : pPit.GetValue(null, null) as LevelPit;
        if (pit != null) return pit;
        if (!ReferenceEquals(pitLevel, Level.Current)) { pitLevel = Level.Current; pitCache = null; pitSearchFrame = -1000; }
        if (pitCache == null && Time.frameCount - pitSearchFrame >= 60)
        {
            pitSearchFrame = Time.frameCount;
            pitCache = UnityEngine.Object.FindObjectOfType(typeof(LevelPit)) as LevelPit;
        }
        return pitCache;
    }

    static float F(FieldInfo f, object o)
    {
        if (f == null || o == null) return 0f;
        try
        {
            object v = f.GetValue(o);
            if (v is bool) return (bool)v ? 1f : 0f;
            return v == null ? 0f : Convert.ToSingle(v);
        }
        catch { return 0f; }
    }

    static bool Alive(Component c) { return c != null && c.gameObject.activeInHierarchy; }

    public static void Write(float[] obs, Level lvl)
    {
        try { WritePit(obs); } catch { }
        SaltbakerLevel lv = lvl as SaltbakerLevel;
        if (lv == null) return;
        try { WriteSaltbaker(obs, lv); } catch { }
    }

    static void WritePit(float[] obs)
    {
        LevelPit pit = FindPit();
        if (Alive(pit))
        {
            obs[Proto.I_PIT_ON] = 1f;
            obs[Proto.I_PIT_Y] = pit.transform.position.y + F(fPitExtra, pit);
        }
        AbstractPlayerController p = PlayerManager.GetPlayer(PlayerId.PlayerOne);
        if (p != null) obs[Proto.I_P_FEET_Y] = p.transform.position.y;
        CupheadLevelCamera cam = CupheadLevelCamera.Current;
        if (cam != null)
        {
            obs[Proto.I_CAM_X] = cam.transform.position.x;
            obs[Proto.I_CAM_Y] = cam.transform.position.y;
        }
    }

    static void WriteSaltbaker(float[] obs, SaltbakerLevel lv)
    {
        obs[Proto.I_Y_SCROLL] = F(fYScroll, lv);
        obs[Proto.I_CRACK_ON] = F(fCrack, lv);

        SaltbakerLevelSaltbaker boss = fBoss == null ? null : fBoss.GetValue(lv) as SaltbakerLevelSaltbaker;
        if (boss != null)
        {
            float[] next = fNextAttack == null ? null : fNextAttack.GetValue(boss) as float[];
            if (next != null)
                for (int i = 0; i < next.Length && i < Proto.N_NEXT_ATTACK; i++) obs[Proto.NEXT_ATTACK0 + i] = next[i];
            obs[Proto.I_TURRET_NEXT] = F(fTurretIndex, boss);
            obs[Proto.I_TURRET_DIR] = F(fTurretDir, boss);
            obs[Proto.I_BOSS_ON_LEFT] = F(fOnLeft, boss);
            obs[Proto.I_PHASE2_STARTED] = F(fPhaseTwo, boss);
            obs[Proto.I_PHASE2_HP_PRED] = F(fHpPred, boss);
            Array turrets = fTurrets == null ? null : fTurrets.GetValue(boss) as Array;
            if (turrets != null)
            {
                for (int i = 0; i < turrets.Length && i < MAX_TURRETS; i++)
                {
                    SaltbakerLevelFeistTurret t = turrets.GetValue(i) as SaltbakerLevelFeistTurret;
                    if (t == null) continue;
                    int o = Proto.TURRET_ST0 + i * Proto.TURRET_ST_DIM;
                    object on = pTurretOn == null ? null : pTurretOn.GetValue(t, null);
                    obs[o] = (on is bool && (bool)on) ? 1f : 0f;
                    obs[o + 1] = F(fTurretHealth, t);
                    obs[o + 2] = F(fTurretPink, t);
                    obs[o + 3] = t.transform.position.x;
                }
            }
        }

        SaltbakerLevelBouncer bouncer = fBouncer == null ? null : fBouncer.GetValue(lv) as SaltbakerLevelBouncer;
        if (bouncer != null) obs[Proto.I_BOUNCER_DEAD] = F(fBouncerDead, bouncer);

        SaltbakerLevelPillarHandler ph = fPillar == null ? null : fPillar.GetValue(lv) as SaltbakerLevelPillarHandler;
        if (ph != null)
        {
            obs[Proto.I_PILLAR_TIMER] = F(fPhaseTimer, ph);
            obs[Proto.I_SUPPRESS_CENTER] = F(fSuppress, ph);
            SaltbakerLevelHeart heart = fHeart == null ? null : fHeart.GetValue(ph) as SaltbakerLevelHeart;
            if (heart != null)
            {
                object d = fHeartDir == null ? null : fHeartDir.GetValue(heart);
                if (d is Vector3) { obs[Proto.I_HEART_DX] = ((Vector3)d).x; obs[Proto.I_HEART_DY] = ((Vector3)d).y; }
                obs[Proto.I_HEART_SPEED] = F(fHeartSpeed, heart);
                obs[Proto.I_HEART_MOVING] = F(fHeartMoving, heart);
            }
        }
    }
}
