// Replaces player one's Rewired input with the agent's action bitmask.
// Cuphead reads input through Rewired.Player with action ids equal to the CupheadButton enum,
// so patching Rewired covers every code path the game uses to read buttons and axes.
using System;
using System.Collections.Generic;
using System.Reflection;
using BepInEx.Logging;
using HarmonyLib;

public static class InputOverride
{
    public static bool Active;
    public static Rewired.Player Target;
    public static int Cur;   // action used in the current frame
    public static int Prev;  // action used in the previous frame (for Down/Up edges)
    public static ManualLogSource Log;

    static readonly HashSet<string> seen = new HashSet<string>();
    static bool installed;

    const int MOVE_H = 0, MOVE_V = 1, JUMP = 2, SHOOT = 3, SUPER = 4, LOCK = 6, DASH = 7;

    public static void Install(Harmony h, Type playerType)
    {
        if (installed) return;
        installed = true;
        Type I = typeof(int);
        Patch(h, playerType, "GetButton", new[] { I }, "Pre_Button");
        Patch(h, playerType, "GetButtonDown", new[] { I }, "Pre_ButtonDown");
        Patch(h, playerType, "GetButtonUp", new[] { I }, "Pre_ButtonUp");
        Patch(h, playerType, "GetButtonPrev", new[] { I }, "Pre_ButtonPrev");
        Patch(h, playerType, "GetButtonSinglePressHold", new[] { I }, "Pre_Button");
        Patch(h, playerType, "GetButtonSinglePressDown", new[] { I }, "Pre_ButtonDown");
        Patch(h, playerType, "GetButtonSinglePressUp", new[] { I }, "Pre_ButtonUp");
        Patch(h, playerType, "GetAxis", new[] { I }, "Pre_Axis");
        Patch(h, playerType, "GetAxisRaw", new[] { I }, "Pre_Axis");
        Patch(h, playerType, "GetAxisPrev", new[] { I }, "Pre_AxisPrev");
        Patch(h, playerType, "GetAxisRawPrev", new[] { I }, "Pre_AxisPrev");
        Patch(h, playerType, "GetAnyButton", Type.EmptyTypes, "Pre_AnyButton");
        Patch(h, playerType, "GetAnyButtonDown", Type.EmptyTypes, "Pre_AnyButtonDown");
        // Not emulated: only logged, so we learn whether the game relies on them.
        Patch(h, playerType, "GetButtonDoublePressDown", new[] { I }, "Pre_LogOnly");
        Patch(h, playerType, "GetButtonDoublePressHold", new[] { I }, "Pre_LogOnly");
        Patch(h, playerType, "GetButtonTimedPress", new[] { I, typeof(float) }, "Pre_LogOnly");
        Log.LogInfo("[input] Rewired patches installed on " + playerType.FullName);
    }

    static void Patch(Harmony h, Type t, string name, Type[] args, string prefix)
    {
        MethodInfo orig = AccessTools.Method(t, name, args);
        if (orig == null) { Log.LogWarning("[input] " + t.Name + "." + name + " not found"); return; }
        if (orig.IsAbstract) { Log.LogWarning("[input] " + t.Name + "." + name + " is abstract, skipped"); return; }
        h.Patch(orig, new HarmonyMethod(typeof(InputOverride), prefix));
    }

    static bool Mine(Rewired.Player p) { return Active && p != null && ReferenceEquals(p, Target); }

    static void Seen(MethodBase m, int id)
    {
        string k = m.Name + ":" + id;
        if (seen.Add(k)) Log.LogInfo("[input] game queried " + k);
    }

    // What the human is pressing this frame, as an action mask (call with Active = false so the
    // patched getters pass through to Rewired).
    public static int ReadHuman(Rewired.Player p)
    {
        if (p == null) return 0;
        int m = 0;
        float h = p.GetAxis(MOVE_H), v = p.GetAxis(MOVE_V);
        if (h < -0.5f) m |= Proto.A_LEFT; else if (h > 0.5f) m |= Proto.A_RIGHT;
        if (v > 0.5f) m |= Proto.A_UP; else if (v < -0.5f) m |= Proto.A_DOWN;
        if (p.GetButton(JUMP)) m |= Proto.A_JUMP;
        if (p.GetButton(SHOOT)) m |= Proto.A_SHOOT;
        if (p.GetButton(DASH)) m |= Proto.A_DASH;
        if (p.GetButton(SUPER)) m |= Proto.A_SUPER;
        if (p.GetButton(LOCK)) m |= Proto.A_LOCK;
        return m;
    }

    public static float AxisOf(int mask, int id)
    {
        if (id == MOVE_H) return ((mask & Proto.A_RIGHT) != 0 ? 1f : 0f) - ((mask & Proto.A_LEFT) != 0 ? 1f : 0f);
        if (id == MOVE_V) return ((mask & Proto.A_UP) != 0 ? 1f : 0f) - ((mask & Proto.A_DOWN) != 0 ? 1f : 0f);
        return 0f;
    }

    public static bool Btn(int mask, int id)
    {
        switch (id)
        {
            case MOVE_H:
            case MOVE_V: return AxisOf(mask, id) != 0f;
            case JUMP: return (mask & Proto.A_JUMP) != 0;
            case SHOOT: return (mask & Proto.A_SHOOT) != 0;
            case SUPER: return (mask & Proto.A_SUPER) != 0;
            case LOCK: return (mask & Proto.A_LOCK) != 0;
            case DASH: return (mask & Proto.A_DASH) != 0;
            default: return false;  // pause, weapon switch, menus: never pressed by the agent
        }
    }

    static bool Pre_Button(Rewired.Player __instance, int actionId, ref bool __result, MethodBase __originalMethod)
    {
        if (!Mine(__instance)) return true;
        Seen(__originalMethod, actionId);
        __result = Btn(Cur, actionId);
        return false;
    }

    static bool Pre_ButtonDown(Rewired.Player __instance, int actionId, ref bool __result, MethodBase __originalMethod)
    {
        if (!Mine(__instance)) return true;
        Seen(__originalMethod, actionId);
        __result = Btn(Cur, actionId) && !Btn(Prev, actionId);
        return false;
    }

    static bool Pre_ButtonUp(Rewired.Player __instance, int actionId, ref bool __result, MethodBase __originalMethod)
    {
        if (!Mine(__instance)) return true;
        Seen(__originalMethod, actionId);
        __result = !Btn(Cur, actionId) && Btn(Prev, actionId);
        return false;
    }

    static bool Pre_ButtonPrev(Rewired.Player __instance, int actionId, ref bool __result, MethodBase __originalMethod)
    {
        if (!Mine(__instance)) return true;
        Seen(__originalMethod, actionId);
        __result = Btn(Prev, actionId);
        return false;
    }

    static bool Pre_Axis(Rewired.Player __instance, int actionId, ref float __result, MethodBase __originalMethod)
    {
        if (!Mine(__instance)) return true;
        Seen(__originalMethod, actionId);
        __result = AxisOf(Cur, actionId);
        return false;
    }

    static bool Pre_AxisPrev(Rewired.Player __instance, int actionId, ref float __result, MethodBase __originalMethod)
    {
        if (!Mine(__instance)) return true;
        Seen(__originalMethod, actionId);
        __result = AxisOf(Prev, actionId);
        return false;
    }

    static bool Pre_AnyButton(Rewired.Player __instance, ref bool __result, MethodBase __originalMethod)
    {
        if (!Mine(__instance)) return true;
        Seen(__originalMethod, -1);
        __result = Cur != 0;
        return false;
    }

    static bool Pre_AnyButtonDown(Rewired.Player __instance, ref bool __result, MethodBase __originalMethod)
    {
        if (!Mine(__instance)) return true;
        Seen(__originalMethod, -1);
        __result = (Cur & ~Prev) != 0;
        return false;
    }

    static bool Pre_LogOnly(Rewired.Player __instance, int actionId, MethodBase __originalMethod)
    {
        if (Mine(__instance)) Seen(__originalMethod, actionId);
        return true;
    }
}
