// Saltbaker stage 2: the player shoots the salt-shaker turrets (SaltbakerLevelFeistTurret); a turret's damage
// reaches the boss only when it dies, through SaltbakerLevelSaltbaker.DamageSaltbaker, and it then respawns.
// These counters let a reward pay for the damage while it is dealt instead of in one lump per kill:
//   unpaid[i]  damage dealt to turret i's current life, cleared when that turret's death is paid to the boss
//   paid       boss HP taken by turret deaths this fight, kills = number of those payments
//   turretHp   a turret's full health (startHealth)
// They reset whenever Level.Current changes (every RESET reloads the level).
using System;
using System.Reflection;
using BepInEx.Logging;
using HarmonyLib;

static class TurretStats
{
    public const int MAX = 8;
    static readonly float[] unpaid = new float[MAX];
    static float paid, kills, turretHp;
    static object level;
    static FieldInfo fHealth, fStartHealth, fIndex;
    static ManualLogSource log;
    static int logged;
    static bool installed;

    public static void Install(Harmony h, ManualLogSource logger)
    {
        if (installed) return;
        installed = true;
        log = logger;
        try
        {
            Type t = typeof(SaltbakerLevelFeistTurret);
            fHealth = AccessTools.Field(t, "health");
            fStartHealth = AccessTools.Field(t, "startHealth");
            fIndex = AccessTools.Field(t, "index");
            MethodInfo dmg = AccessTools.Method(t, "OnDamageTaken");
            MethodInfo pay = AccessTools.Method(typeof(SaltbakerLevelSaltbaker), "DamageSaltbaker");
            if (fHealth == null || fIndex == null || dmg == null || pay == null)
            {
                log.LogWarning("turret stats unavailable: turret fields or methods not found");
                return;
            }
            h.Patch(dmg, new HarmonyMethod(typeof(TurretStats), "PreDamage"), new HarmonyMethod(typeof(TurretStats), "PostDamage"));
            h.Patch(pay, null, new HarmonyMethod(typeof(TurretStats), "PostPay"));
            log.LogInfo("turret stats installed");
        }
        catch (Exception e) { log.LogError("turret stats failed: " + e); }
    }

    static void Sync()
    {
        if (ReferenceEquals(level, Level.Current)) return;
        level = Level.Current;
        Array.Clear(unpaid, 0, MAX);
        paid = kills = turretHp = 0f;
        logged = 0;
    }

    static float Health(object turret) { return Convert.ToSingle(fHealth.GetValue(turret)); }

    static void PreDamage(SaltbakerLevelFeistTurret __instance, out float __state)
    {
        __state = Health(__instance);
    }

    static void PostDamage(SaltbakerLevelFeistTurret __instance, float __state)
    {
        Sync();
        float applied = Math.Max(0f, __state - Math.Max(Health(__instance), 0f));
        int i = Convert.ToInt32(fIndex.GetValue(__instance));
        if (i >= 0 && i < MAX) unpaid[i] += applied;
        if (fStartHealth != null) turretHp = Convert.ToSingle(fStartHealth.GetValue(__instance));
    }

    // DamageSaltbaker(float damage, int turret index)
    static void PostPay(object[] __args)
    {
        Sync();
        float amount = Convert.ToSingle(__args[0]);
        int i = Convert.ToInt32(__args[1]);
        if (logged < 12)
        {
            logged++;
            log.LogInfo("[turret] kill paid " + amount + " to the boss, turret " + i + ", unpaid was "
                        + (i >= 0 && i < MAX ? unpaid[i] : -1f) + ", turret health " + turretHp);
        }
        paid += amount;
        kills += 1f;
        if (i >= 0 && i < MAX) unpaid[i] = 0f;
    }

    public static void Write(float[] obs)
    {
        Sync();
        float sum = 0f;
        for (int i = 0; i < MAX; i++) sum += unpaid[i];
        obs[Proto.I_TURRET_UNPAID] = sum;
        obs[Proto.I_TURRET_PAID] = paid;
        obs[Proto.I_TURRET_KILLS] = kills;
        obs[Proto.I_TURRET_HP] = turretHp;
    }
}
