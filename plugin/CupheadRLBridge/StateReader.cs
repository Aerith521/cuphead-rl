// Builds the observation vector (layout in Proto.cs) from live game objects.
using System;
using System.Collections.Generic;
using System.Reflection;
using HarmonyLib;
using UnityEngine;

public static class StateReader
{
    public static int FrameSinceReset;

    static readonly float[] obs = new float[Proto.OBS_LEN];
    public static float[] Last { get { return obs; } }  // the last observation built (demo overlay)

    public static bool SkipFailed;  // set by the bridge after each RESET

    // v0.3.5: the collider list comes from one Physics2D query over the whole level instead of
    // FindObjectsOfType (which walks every object and allocates), and each collider's components are
    // looked up once per level (ColInfo cache) instead of up to six GetComponent calls per step.
    // Legacy = the v0.3.4 path (CONFIG arg0 bit4), kept so both can be compared on the same frame.
    static bool legacy;
    public static bool Legacy
    {
        get { return legacy; }
        set { if (value != legacy) { legacy = value; cacheFrame = -1000; } }  // rebuild with the other path
    }
    const float FAR = 100000f;
    static Collider2D[] found = new Collider2D[512];
    static readonly ContactFilter2D everything = MakeFilter();
    struct ColInfo { public bool target, parryEffect, basicDamage; public AbstractProjectile proj; public LevelPlatform platform; }
    static readonly Dictionary<int, ColInfo> colInfo = new Dictionary<int, ColInfo>(1024);

    static ContactFilter2D MakeFilter()
    {
        ContactFilter2D f = new ContactFilter2D();
        f.useTriggers = true;     // most hazards are triggers
        f.useLayerMask = false;   // every layer
        f.useDepth = false;
        f.useNormalAngle = false;
        return f;
    }

    static readonly FieldInfo fSmall = AccessTools.Field(typeof(SlimeLevel), "smallSlime");
    static readonly FieldInfo fBig = AccessTools.Field(typeof(SlimeLevel), "bigSlime");
    static readonly FieldInfo fTomb = AccessTools.Field(typeof(SlimeLevel), "tombStone");
    static readonly FieldInfo fSlimeDir = AccessTools.Field(typeof(SlimeLevelSlime), "facingDirection");
    static readonly FieldInfo fTombDir = AccessTools.Field(typeof(SlimeLevelTombstone), "direction");

    // Saltbaker (DLC final boss)
    static readonly FieldInfo fSaltBoss = AccessTools.Field(typeof(SaltbakerLevel), "saltbaker");
    static readonly FieldInfo fSaltBouncer = AccessTools.Field(typeof(SaltbakerLevel), "saltbakerBouncer");
    static readonly FieldInfo fSaltPillar = AccessTools.Field(typeof(SaltbakerLevel), "saltbakerPillarHandler");
    static readonly FieldInfo fSaltAttack = AccessTools.Field(typeof(SaltbakerLevelSaltbaker), "currentAttack");
    static readonly FieldInfo fSaltBody = AccessTools.Field(typeof(SaltbakerLevelSaltbaker), "phaseOneCollider");
    static readonly FieldInfo fSaltHeart = AccessTools.Field(typeof(SaltbakerLevelPillarHandler), "darkHeart");

    // Player extras (fields read by reflection: their visibility is not known at compile time)
    static readonly FieldInfo fIsChalice = AccessTools.Field(typeof(PlayerStatsManager), "isChalice");
    static readonly FieldInfo fHealthMax = AccessTools.Field(typeof(PlayerStatsManager), "<HealthMax>k__BackingField");
    static readonly FieldInfo fHealth = AccessTools.Field(typeof(PlayerStatsManager), "<Health>k__BackingField");
    static readonly MethodInfo mHealthChanged = AccessTools.Method(typeof(PlayerStatsManager), "OnHealthChanged", Type.EmptyTypes);
    static readonly FieldInfo fAllowInput = AccessTools.Field(typeof(LevelPlayerMotor), "allowInput");
    static readonly PropertyInfo pScoring = AccessTools.Property(typeof(Level), "ScoringData");
    static readonly FieldInfo fGlobalInv = AccessTools.Field(typeof(PlayerStatsManager), "<GlobalInvincibility>k__BackingField");
    static readonly PropertyInfo pDJumped = AccessTools.Property(typeof(LevelPlayerMotor), "ChaliceDoubleJumped");
    static readonly PropertyInfo pDuckDashed = AccessTools.Property(typeof(LevelPlayerMotor), "ChaliceDuckDashed");

    // Solids and targets
    static readonly FieldInfo fCanFall = AccessTools.Field(typeof(LevelPlatform), "canFallThrough");
    static readonly FieldInfo fDrType = AccessTools.Field(typeof(DamageReceiver), "type");
    static readonly FieldInfo fDrChild = AccessTools.Field(typeof(DamageReceiverChild), "receiver");
    static readonly int layerGround = LayerMask.NameToLayer("Bounds_Ground");
    static readonly int layerWalls = LayerMask.NameToLayer("Bounds_Walls");
    static readonly int layerCeiling = LayerMask.NameToLayer("Bounds_Ceiling");
    static readonly int layerProjectile = LayerMask.NameToLayer("Projectile");

    // Boss properties: every boss level keeps its LevelProperties.<Boss> in a field named "properties".
    // The base class AbstractLevelProperties<STATE, PATTERN, STATE_NAMES> is generic, so it is read by
    // reflection, cached per level class.
    sealed class PropsInfo
    {
        public FieldInfo props, total, states, stateIndex, stateName;
        public PropertyInfo current;
        public MethodInfo skip;
    }
    static readonly Dictionary<Type, PropsInfo> propsInfo = new Dictionary<Type, PropsInfo>();
    // Stage ordinals depend only on the state list and index, so they are recomputed only when those change.
    static object stageProps;
    static int stageIndex = -2, stageName = -1, stageOrd = -1, stageCount;

    struct Haz { public float x, y, w, h, type, parry, id, d2; }
    struct Box { public float x, y, w, h, kind, d2; }

    // FindObjectsOfType costs ~0.7 ms, so the hazard collider list is rebuilt only every
    // REFRESH_FRAMES frames or when the level changes; positions are read fresh every call.
    // v0.3.2: 15 -> 4 (once per step at frame skip 4), so a new projectile shows up at the next step.
    const int REFRESH_FRAMES = 4;
    static readonly List<Collider2D> cache = new List<Collider2D>(64);
    static readonly List<float> cacheType = new List<float>(64);
    static readonly List<AbstractProjectile> cacheProj = new List<AbstractProjectile>(64);
    static readonly List<Collider2D> solidCache = new List<Collider2D>(32);
    static readonly List<float> solidKind = new List<float>(32);
    static readonly List<Collider2D> targetCache = new List<Collider2D>(16);
    static readonly List<Box> boxes = new List<Box>(32);
    static readonly Comparison<Box> boxByDist = delegate(Box a, Box b)
    {
        int c = a.d2.CompareTo(b.d2); if (c != 0) return c;
        c = a.x.CompareTo(b.x); if (c != 0) return c;
        c = a.y.CompareTo(b.y); if (c != 0) return c;
        c = a.w.CompareTo(b.w); if (c != 0) return c;
        c = a.h.CompareTo(b.h); if (c != 0) return c;
        return a.kind.CompareTo(b.kind);
    };
    static int cacheFrame = -1000;
    static Level cacheLevel;
    static readonly List<Haz> haz = new List<Haz>(64);
    static readonly Comparison<Haz> byDist = delegate(Haz a, Haz b)
    {
        int c = a.d2.CompareTo(b.d2); if (c != 0) return c;
        c = a.x.CompareTo(b.x); if (c != 0) return c;
        c = a.y.CompareTo(b.y); if (c != 0) return c;
        c = a.w.CompareTo(b.w); if (c != 0) return c;
        c = a.h.CompareTo(b.h); if (c != 0) return c;
        c = a.type.CompareTo(b.type); if (c != 0) return c;
        c = a.parry.CompareTo(b.parry); if (c != 0) return c;
        return a.id.CompareTo(b.id);
    };

    // v0.3.6: an id per collider that Python can match from step to step (instance ids folded into
    // 1..8388607 so a float32 holds them exactly)
    static float IdOf(UnityEngine.Object o)
    {
        int m = o.GetInstanceID() % 8388607;
        if (m < 0) m += 8388607;
        return m + 1;
    }

    // v0.3.6: the player's own collider (cached per player object)
    static AbstractPlayerController pColOwner;
    static Collider2D pCol;
    static Collider2D PlayerCollider(AbstractPlayerController p)
    {
        if (!ReferenceEquals(p, pColOwner) || pCol == null)
        {
            pColOwner = p;
            pCol = p.GetComponent<Collider2D>();
        }
        return pCol;
    }

    public static float[] Build()
    {
        Array.Clear(obs, 0, obs.Length);
        obs[Proto.I_FRAME] = FrameSinceReset;
        obs[Proto.I_GLOBAL_SPEED] = CupheadTime.GlobalSpeed;
        obs[Proto.I_BOSS_HP] = -1f;
        obs[Proto.I_BOSS_PHASE] = -1f;

        Vector3 pc = Vector3.zero;
        AbstractPlayerController p = PlayerManager.GetPlayer(PlayerId.PlayerOne);
        if (p != null)
        {
            pc = p.center;
            obs[Proto.I_P_X] = pc.x;
            obs[Proto.I_P_Y] = pc.y;
            obs[Proto.I_DEAD] = p.IsDead ? 1f : 0f;
            Collider2D pcol = PlayerCollider(p);
            if (pcol != null)
            {
                Bounds pb = pcol.bounds;
                obs[Proto.PBOX0] = pb.center.x;
                obs[Proto.PBOX0 + 1] = pb.center.y;
                obs[Proto.PBOX0 + 2] = pb.size.x;
                obs[Proto.PBOX0 + 3] = pb.size.y;
            }
            PlayerStatsManager st = p.stats;
            if (st != null)
            {
                obs[Proto.I_P_HP] = st.Health;
                obs[Proto.I_P_SUPER] = st.SuperMeter;
                obs[Proto.I_P_HP_MAX] = st.HealthMax;
                obs[Proto.I_P_CHALICE] = Flag(fIsChalice, st);
            }
            LevelPlayerController lp = p as LevelPlayerController;
            if (lp != null)
            {
                obs[Proto.I_P_VULNERABLE] = lp.CanTakeDamage ? 1f : 0f;
                obs[Proto.I_P_DUCKING] = lp.Ducking ? 1f : 0f;
                LevelPlayerMotor m = lp.motor;
                if (m != null)
                {
                    obs[Proto.I_P_GROUNDED] = m.Grounded ? 1f : 0f;
                    obs[Proto.I_P_DASHING] = m.Dashing ? 1f : 0f;
                    obs[Proto.I_P_PARRYING] = m.Parrying ? 1f : 0f;
                    obs[Proto.I_P_DJUMPED] = Flag(pDJumped, m);
                    obs[Proto.I_P_ROLLING] = Flag(pDuckDashed, m);
                    obs[Proto.I_P_INPUT] = Flag(fAllowInput, m);
                }
            }
        }

        Level lvl = Level.Current;
        if (lvl != null)
        {
            obs[Proto.I_LEVEL_TIME] = lvl.LevelTime;
            obs[Proto.I_STARTED] = lvl.Started ? 1f : 0f;
            obs[Proto.I_ENDING] = lvl.Ending ? 1f : 0f;
            obs[Proto.I_WON] = Level.Won ? 1f : 0f;
            obs[Proto.I_SCENE] = (int)lvl.CurrentScene;
            LevelScoringData sd = pScoring == null ? null : pScoring.GetValue(null, null) as LevelScoringData;
            if (sd != null)
            {
                obs[Proto.I_N_PARRIES] = sd.numParries;
                obs[Proto.I_SUPER_USED] = sd.superMeterUsed;
            }
            obs[Proto.I_MODE] = (int)Level.CurrentMode;
            ReadProps(lvl);
            SlimeLevel sl = lvl as SlimeLevel;
            if (sl != null) ReadSlime(sl);
            SaltbakerLevel sb = lvl as SaltbakerLevel;
            if (sb != null) ReadSaltbaker(sb);
            SaltState.Write(obs, lvl);
        }
        obs[Proto.I_SKIP_FAILED] = SkipFailed ? 1f : 0f;

        if (Time.frameCount - cacheFrame >= REFRESH_FRAMES || !ReferenceEquals(cacheLevel, Level.Current)) RefreshCache();
        ReadHazards(pc);
        ReadSolids(pc);
        ReadTargets(pc);
        return obs;
    }

    static float Flag(FieldInfo f, object o)
    {
        if (f == null || o == null) return 0f;
        object v = f.GetValue(o);
        return (v is bool && (bool)v) ? 1f : 0f;
    }

    static float Flag(PropertyInfo pi, object o)
    {
        if (pi == null || o == null) return 0f;
        object v = pi.GetValue(o, null);
        return (v is bool && (bool)v) ? 1f : 0f;
    }

    static bool Alive(Component c) { return c != null && c.gameObject.activeInHierarchy; }

    // ------------------------------------------------------------------ boss properties and stages
    static PropsInfo Info(Level lvl)
    {
        Type t = lvl.GetType();
        PropsInfo pi;
        if (propsInfo.TryGetValue(t, out pi)) return pi;
        pi = null;
        FieldInfo f = AccessTools.Field(t, "properties");
        if (f != null)
        {
            Type pt = f.FieldType;
            pi = new PropsInfo();
            pi.props = f;
            pi.total = AccessTools.Field(pt, "TotalHealth");
            pi.states = AccessTools.Field(pt, "states");
            pi.stateIndex = AccessTools.Field(pt, "stateIndex");
            pi.current = AccessTools.Property(pt, "CurrentHealth");
            pi.skip = AccessTools.Method(pt, "DealDamageToNextNamedState");
            if (pi.states != null && pi.states.FieldType.IsArray)
                pi.stateName = AccessTools.Field(pi.states.FieldType.GetElementType(), "stateName");
            if (pi.total == null || pi.current == null || pi.states == null || pi.stateIndex == null || pi.stateName == null)
                pi = null;
        }
        propsInfo[t] = pi;
        return pi;
    }

    static void ReadProps(Level lvl)
    {
        obs[Proto.I_STAGE_NAME] = -1f;
        obs[Proto.I_STAGE_ORD] = -1f;
        PropsInfo pi = Info(lvl);
        if (pi == null) return;
        object props = pi.props.GetValue(lvl);
        if (props == null) return;
        obs[Proto.I_BOSS_HP] = Convert.ToSingle(pi.current.GetValue(props, null));
        obs[Proto.I_BOSS_HP_MAX] = Convert.ToSingle(pi.total.GetValue(props));
        UpdateStage(pi, props);
        obs[Proto.I_STAGE_NAME] = stageName;
        obs[Proto.I_STAGE_INDEX] = stageIndex;
        obs[Proto.I_STAGE_ORD] = stageOrd;
        obs[Proto.I_N_STAGES] = stageCount;
    }

    static void UpdateStage(PropsInfo pi, object props)
    {
        int index = Convert.ToInt32(pi.stateIndex.GetValue(props));
        if (ReferenceEquals(props, stageProps) && index == stageIndex) return;
        stageProps = props;
        stageIndex = index;
        stageName = -1;
        stageOrd = -1;
        stageCount = 0;
        Array states = pi.states.GetValue(props) as Array;
        if (states == null) return;
        string prev = null;
        for (int i = 0; i < states.Length; i++)
        {
            object nm = pi.stateName.GetValue(states.GetValue(i));
            string n = nm.ToString();
            if (i == index) stageName = Convert.ToInt32(nm);
            if (n != "Generic" && n != prev) { stageCount++; prev = n; }
            if (i == index) stageOrd = stageCount - 1;
        }
    }

    // Named stage ordinal of the level's boss (0 = first stage), -1 if the level has no readable stages.
    public static int StageOrd(Level lvl)
    {
        if (lvl == null) return -1;
        PropsInfo pi = Info(lvl);
        if (pi == null) return -1;
        object props = pi.props.GetValue(lvl);
        if (props == null) return -1;
        UpdateStage(pi, props);
        return stageOrd;
    }

    // Deals exactly enough damage to reach the boss's next named stage (the game's own helper).
    public static bool SkipStage(Level lvl)
    {
        PropsInfo pi = Info(lvl);
        if (pi == null || pi.skip == null) return false;
        object props = pi.props.GetValue(lvl);
        if (props == null) return false;
        pi.skip.Invoke(props, null);
        return true;
    }

    public static void SetInvincible(bool on)
    {
        if (fGlobalInv != null) fGlobalInv.SetValue(null, on);
    }

    // Writes the HP (and raises the maximum to match) straight into the stats, then lets the game
    // tell its listeners (HUD). v0.3.0 called SetHealth(int), which left the HP unchanged.
    public static bool SetPlayerHealth(int hp)
    {
        AbstractPlayerController p = PlayerManager.GetPlayer(PlayerId.PlayerOne);
        if (p == null || p.stats == null || fHealth == null) return false;
        if (fHealthMax != null && p.stats.HealthMax < hp) fHealthMax.SetValue(p.stats, hp);
        fHealth.SetValue(p.stats, hp);
        if (mHealthChanged != null)
        {
            try { mHealthChanged.Invoke(p.stats, null); } catch (Exception) { }
        }
        return p.stats.Health == hp;
    }

    // ------------------------------------------------------------------ boss-specific parts
    static void ReadSaltbaker(SaltbakerLevel lv)
    {
        int ord = (int)obs[Proto.I_STAGE_ORD];
        obs[Proto.I_BOSS_PHASE] = ord;
        SaltbakerLevelSaltbaker boss = fSaltBoss.GetValue(lv) as SaltbakerLevelSaltbaker;
        if (Alive(boss) && ord <= 1) obs[Proto.I_BOSS_STATE] = Convert.ToInt32(fSaltAttack.GetValue(boss));
        // Position of the part that takes the damage: stage 1 his body collider (his transform stays at
        // the origin), stage 2 his transform (the turrets are in the target block), stage 3 the bouncer,
        // stage 4 the dark heart.
        Vector3 bp = Vector3.zero;
        bool have = false;
        if (ord == 0 && Alive(boss))
        {
            Collider2D body = fSaltBody == null ? null : fSaltBody.GetValue(boss) as Collider2D;
            if (Usable(body)) { bp = body.bounds.center; have = true; }
        }
        else if (ord == 2)
        {
            Component b = fSaltBouncer.GetValue(lv) as Component;
            if (Alive(b)) { bp = b.transform.position; have = true; }
        }
        else if (ord >= 3)
        {
            Component ph = fSaltPillar.GetValue(lv) as Component;
            Component heart = (ph == null || fSaltHeart == null) ? null : fSaltHeart.GetValue(ph) as Component;
            if (Alive(heart)) { bp = heart.transform.position; have = true; }
        }
        if (!have && Alive(boss)) { bp = boss.transform.position; have = true; }
        if (have)
        {
            obs[Proto.I_BOSS_X] = bp.x;
            obs[Proto.I_BOSS_Y] = bp.y;
        }
        TurretStats.Write(obs);
    }

    static void ReadSlime(SlimeLevel sl)
    {
        SlimeLevelSlime small = fSmall.GetValue(sl) as SlimeLevelSlime;
        SlimeLevelSlime big = fBig.GetValue(sl) as SlimeLevelSlime;
        SlimeLevelTombstone tomb = fTomb.GetValue(sl) as SlimeLevelTombstone;

        if (tomb != null && tomb.gameObject.activeInHierarchy && tomb.state != SlimeLevelTombstone.State.Init)
        {
            SetBoss(2, (int)tomb.state, tomb.transform.position, Convert.ToInt32(fTombDir.GetValue(tomb)));
        }
        else if (small != null && small.gameObject.activeInHierarchy)
        {
            SetBoss(0, (int)small.state, small.transform.position, Convert.ToInt32(fSlimeDir.GetValue(small)));
        }
        else if (big != null && big.gameObject.activeInHierarchy)
        {
            SetBoss(1, (int)big.state, big.transform.position, Convert.ToInt32(fSlimeDir.GetValue(big)));
        }
    }

    static void SetBoss(int phase, int state, Vector3 pos, int dir)
    {
        obs[Proto.I_BOSS_PHASE] = phase;
        obs[Proto.I_BOSS_STATE] = state;
        obs[Proto.I_BOSS_X] = pos.x;
        obs[Proto.I_BOSS_Y] = pos.y;
        obs[Proto.I_BOSS_DIR] = dir;
    }

    static void RefreshCache()
    {
        if (legacy) RefreshCacheLegacy(); else RefreshCacheFast();
    }

    static ColInfo GetInfo(Collider2D c, GameObject go)
    {
        int id = c.GetInstanceID();
        ColInfo ci;
        if (colInfo.TryGetValue(id, out ci)) return ci;
        ci.target = IsTarget(go);
        ci.parryEffect = go.GetComponent<LevelPlayerParryEffect>() != null;
        ci.basicDamage = go.GetComponent<BasicDamageDealingObject>() != null;
        ci.proj = go.GetComponent<AbstractProjectile>();
        ci.platform = go.GetComponent<LevelPlatform>();
        colInfo[id] = ci;
        return ci;
    }

    // Same classification as RefreshCacheLegacy; tags and layers are read live (a projectile's tag can
    // change when it becomes parryable), components come from the per-collider cache.
    static void RefreshCacheFast()
    {
        cache.Clear(); cacheType.Clear(); cacheProj.Clear();
        solidCache.Clear(); solidKind.Clear(); targetCache.Clear();
        if (!ReferenceEquals(cacheLevel, Level.Current) || colInfo.Count > 20000) colInfo.Clear();
        int n;
        while (true)
        {
            n = Physics2D.OverlapArea(new Vector2(-FAR, -FAR), new Vector2(FAR, FAR), everything, found);
            if (n < found.Length) break;
            found = new Collider2D[found.Length * 2];  // full: there may be more, query again
        }
        for (int i = 0; i < n; i++)
        {
            Collider2D c = found[i];
            found[i] = null;
            GameObject go = c.gameObject;
            ColInfo ci = GetInfo(c, go);
            if (ci.target) targetCache.Add(c);
            float type;
            if (go.CompareTag(Tags.Enemy)) type = 1f;
            else if (go.CompareTag(Tags.EnemyProjectile)) type = 2f;
            else if (go.CompareTag(Tags.Parry))
            {
                if (ci.parryEffect) continue;
                type = 3f;
            }
            else if (ci.basicDamage) type = 1f;
            else if (go.CompareTag(Tags.PlayerProjectile))
            {
                if (ci.proj == null || !ci.proj.CanParry) continue;
                type = 4f;
            }
            else if (go.layer == layerProjectile && !go.CompareTag(Tags.Player))
                type = 2f;
            else
            {
                float kind = SolidKind(go, ci.platform);
                if (kind > 0f) { solidCache.Add(c); solidKind.Add(kind); }
                continue;
            }
            cache.Add(c);
            cacheType.Add(type);
            cacheProj.Add(ci.proj);
        }
        cacheFrame = Time.frameCount;
        cacheLevel = Level.Current;
    }

    static void RefreshCacheLegacy()
    {
        cache.Clear(); cacheType.Clear(); cacheProj.Clear();
        solidCache.Clear(); solidKind.Clear(); targetCache.Clear();
        Collider2D[] cols = UnityEngine.Object.FindObjectsOfType<Collider2D>();
        for (int i = 0; i < cols.Length; i++)
        {
            GameObject go = cols[i].gameObject;
            if (IsTarget(go)) targetCache.Add(cols[i]);
            float type;
            if (go.CompareTag(Tags.Enemy)) type = 1f;
            else if (go.CompareTag(Tags.EnemyProjectile)) type = 2f;
            else if (go.CompareTag(Tags.Parry))
            {
                // the player's own parry effect is tagged Parry too and sits on the player (v0.3.2)
                if (go.GetComponent<LevelPlayerParryEffect>() != null) continue;
                type = 3f;
            }
            else if (go.GetComponent<BasicDamageDealingObject>() != null) type = 1f;  // untagged damage (pillars)
            else if (go.CompareTag(Tags.PlayerProjectile))
            {
                // the player's own shots: only a parryable one is listed (Crackshot's EX), v0.3.3
                AbstractProjectile own = go.GetComponent<AbstractProjectile>();
                if (own == null || !own.CanParry) continue;
                type = 4f;
            }
            else if (go.layer == layerProjectile && !go.CompareTag(Tags.Player))
                type = 2f;  // untagged enemy projectiles on the Projectile layer (Saltbaker's limes), v0.3.2
            else
            {
                float kind = SolidKind(go, go.GetComponent<LevelPlatform>());
                if (kind > 0f) { solidCache.Add(cols[i]); solidKind.Add(kind); }
                continue;
            }
            cache.Add(cols[i]);
            cacheType.Add(type);
            cacheProj.Add(go.GetComponent<AbstractProjectile>());
        }
        cacheFrame = Time.frameCount;
        cacheLevel = Level.Current;
    }

    static bool IsTarget(GameObject go)
    {
        DamageReceiver dr = go.GetComponent<DamageReceiver>();
        if (dr == null && fDrChild != null)
        {
            DamageReceiverChild ch = go.GetComponent<DamageReceiverChild>();
            if (ch != null) dr = fDrChild.GetValue(ch) as DamageReceiver;
        }
        if (dr == null || fDrType == null) return false;
        return Convert.ToInt32(fDrType.GetValue(dr)) == 0;  // DamageReceiver.Type.Enemy
    }

    static float SolidKind(GameObject go, LevelPlatform lp)
    {
        if (lp != null)
        {
            object fall = fCanFall == null ? null : fCanFall.GetValue(lp);
            return (fall is bool && (bool)fall) ? 5f : 4f;
        }
        int layer = go.layer;
        if (layer == layerWalls || go.CompareTag(Tags.Wall)) return 2f;
        if (layer == layerCeiling || go.CompareTag(Tags.Ceiling)) return 3f;
        if (layer == layerGround || go.CompareTag(Tags.Ground)) return 1f;
        return 0f;
    }

    static bool Usable(Collider2D c) { return c != null && c.enabled && c.gameObject.activeInHierarchy; }

    static void ReadSolids(Vector3 pc)
    {
        boxes.Clear();
        for (int i = 0; i < solidCache.Count; i++)
        {
            Collider2D c = solidCache[i];
            if (!Usable(c)) continue;
            Bounds b = c.bounds;
            Box bx;
            bx.x = b.center.x; bx.y = b.center.y; bx.w = b.size.x; bx.h = b.size.y;
            bx.kind = solidKind[i];
            bx.d2 = b.SqrDistance(new Vector3(pc.x, pc.y, b.center.z));  // big floors count by their nearest edge
            boxes.Add(bx);
        }
        WriteBoxes(Proto.I_N_SOLID, Proto.SOLID0, Proto.MAX_SOLID, Proto.SOLID_DIM);
    }

    static void ReadTargets(Vector3 pc)
    {
        boxes.Clear();
        for (int i = 0; i < targetCache.Count; i++)
        {
            Collider2D c = targetCache[i];
            if (!Usable(c)) continue;
            Bounds b = c.bounds;
            Box bx;
            bx.x = b.center.x; bx.y = b.center.y; bx.w = b.size.x; bx.h = b.size.y;
            bx.kind = 0f;
            float dx = bx.x - pc.x, dy = bx.y - pc.y;
            bx.d2 = dx * dx + dy * dy;
            boxes.Add(bx);
        }
        WriteBoxes(Proto.I_N_TARGET, Proto.TARGET0, Proto.MAX_TARGET, Proto.TARGET_DIM);
    }

    static void WriteBoxes(int countIndex, int start, int max, int dim)
    {
        boxes.Sort(boxByDist);
        obs[countIndex] = boxes.Count;
        int n = Math.Min(boxes.Count, max);
        for (int k = 0; k < n; k++)
        {
            int o = start + k * dim;
            Box bx = boxes[k];
            obs[o] = bx.x;
            obs[o + 1] = bx.y;
            obs[o + 2] = bx.w;
            obs[o + 3] = bx.h;
            if (dim > 4) obs[o + 4] = bx.kind;
        }
    }

    static void ReadHazards(Vector3 pc)
    {
        haz.Clear();
        for (int i = 0; i < cache.Count; i++)
        {
            Collider2D c = cache[i];
            if (c == null || !c.enabled) continue;  // destroyed or disabled since the last refresh
            if (!c.gameObject.activeInHierarchy) continue;
            Bounds b = c.bounds;
            Haz hz;
            hz.x = b.center.x;
            hz.y = b.center.y;
            hz.w = b.size.x;
            hz.h = b.size.y;
            hz.type = cacheType[i];
            hz.id = IdOf(c);
            AbstractProjectile ap = cacheProj[i];
            hz.parry = (ap != null && ap.CanParry) ? 1f : 0f;
            if (hz.type == 4f && hz.parry == 0f) continue;  // own EX shot already parried (flying at the boss)
            float dx = hz.x - pc.x, dy = hz.y - pc.y;
            hz.d2 = dx * dx + dy * dy;
            haz.Add(hz);
        }
        haz.Sort(byDist);
        obs[Proto.I_N_HAZ] = haz.Count;
        int n = Math.Min(haz.Count, Proto.MAX_HAZ);
        for (int k = 0; k < n; k++)
        {
            int o = Proto.HEADER + k * Proto.HAZ_DIM;
            Haz hz = haz[k];
            obs[o] = hz.x;
            obs[o + 1] = hz.y;
            obs[o + 2] = hz.w;
            obs[o + 3] = hz.h;
            obs[o + 4] = hz.type;
            obs[o + 5] = hz.parry;
            obs[Proto.HAZ_ID0 + k] = hz.id;
        }
    }

    // Full audit (SceneAudit.cs): which colliders the observation covers, and the fight's object fields.
    public static void DumpAudit(BepInEx.Logging.ManualLogSource log, int tag)
    {
        RefreshCache();
        HashSet<int> hz = new HashSet<int>(), so = new HashSet<int>(), ta = new HashSet<int>();
        for (int i = 0; i < cache.Count; i++) if (cache[i] != null) hz.Add(cache[i].GetInstanceID());
        for (int i = 0; i < solidCache.Count; i++) if (solidCache[i] != null) so.Add(solidCache[i].GetInstanceID());
        for (int i = 0; i < targetCache.Count; i++) if (targetCache[i] != null) ta.Add(targetCache[i].GetInstanceID());
        AbstractPlayerController p = PlayerManager.GetPlayer(PlayerId.PlayerOne);
        Collider2D pc = p == null ? null : PlayerCollider(p);
        SceneAudit.Dump(log, tag, hz, so, ta, pc == null ? 0 : pc.GetInstanceID());
    }

    // Debug: every active collider with tag, layer and components, so hazard filtering can be checked.
    public static void DumpColliders(BepInEx.Logging.ManualLogSource log)
    {
        Collider2D[] cols = UnityEngine.Object.FindObjectsOfType<Collider2D>();
        log.LogInfo("[dump] " + cols.Length + " colliders");
        int shown = 0;
        for (int i = 0; i < cols.Length && shown < 300; i++)
        {
            Collider2D c = cols[i];
            GameObject go = c.gameObject;
            if (!go.activeInHierarchy) continue;
            shown++;
            Bounds b = c.bounds;
            Component[] comps = go.GetComponents<Component>();
            string names = "";
            for (int j = 0; j < comps.Length; j++) names += (j > 0 ? "," : "") + (comps[j] == null ? "null" : comps[j].GetType().Name);
            Transform parent = go.transform.parent;
            log.LogInfo(string.Format("[dump] {0} tag={1} layer={2} enabled={3} trigger={4} centre=({5:F0},{6:F0}) size=({7:F0},{8:F0}) parent={9} comps=[{10}]",
                go.name, go.tag, LayerMask.LayerToName(go.layer), c.enabled, c.isTrigger,
                b.center.x, b.center.y, b.size.x, b.size.y, parent == null ? "-" : parent.name, names));
        }
    }
}
