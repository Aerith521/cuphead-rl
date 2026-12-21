// Full scene audit (CMD_DUMP with arg0 > 0): every active collider, whether the observation covers it
// (hazard / solid / target / player) and every field of the fight's own objects (Saltbaker*, the turrets,
// the boss parts) and of the player's stats, motor and weapons. Written to BepInEx/LogOutput.log between
// "[audit N] begin" and "[audit N] end"; scripts/audit_scene.py drives the fight and summarizes it.
using System;
using System.Collections.Generic;
using System.Reflection;
using System.Text;
using BepInEx.Logging;
using UnityEngine;

static class SceneAudit
{
    const BindingFlags F = BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.DeclaredOnly;
    static readonly string[] playerTypes = {
        "PlayerStatsManager", "LevelPlayerMotor", "LevelPlayerWeaponManager", "LevelPlayerParryController",
        "LevelPlayerController", "LevelPlayerAnimationController" };

    public static void Dump(ManualLogSource log, int tag, HashSet<int> hazards, HashSet<int> solids, HashSet<int> targets,
                            int playerCol)
    {
        log.LogInfo("[audit " + tag + "] begin frame=" + Time.frameCount);
        Collider2D[] cols = UnityEngine.Object.FindObjectsOfType<Collider2D>();
        for (int i = 0; i < cols.Length; i++)
        {
            Collider2D c = cols[i];
            GameObject go = c.gameObject;
            if (!go.activeInHierarchy) continue;
            int id = c.GetInstanceID();
            string cov = id == playerCol ? "player" : hazards.Contains(id) ? "hazard" : solids.Contains(id) ? "solid"
                       : targets.Contains(id) ? "target" : "none";
            Bounds b = c.bounds;
            Component[] comps = go.GetComponents<Component>();
            StringBuilder names = new StringBuilder();
            for (int j = 0; j < comps.Length; j++)
            {
                if (j > 0) names.Append(',');
                names.Append(comps[j] == null ? "null" : comps[j].GetType().Name);
            }
            Transform parent = go.transform.parent;
            log.LogInfo(string.Format("[audit {0}] col cov={1} name={2} tag={3} layer={4} enabled={5} trigger={6} centre=({7:F0},{8:F0}) size=({9:F0},{10:F0}) parent={11} comps=[{12}]",
                tag, cov, go.name, go.tag, LayerMask.LayerToName(go.layer), c.enabled, c.isTrigger,
                b.center.x, b.center.y, b.size.x, b.size.y, parent == null ? "-" : parent.name, names));
        }
        MonoBehaviour[] all = UnityEngine.Object.FindObjectsOfType<MonoBehaviour>();
        for (int i = 0; i < all.Length; i++)
        {
            MonoBehaviour m = all[i];
            if (m == null) continue;
            string tn = m.GetType().Name;
            bool fight = tn.IndexOf("Saltbaker", StringComparison.OrdinalIgnoreCase) >= 0;
            if (!fight && Array.IndexOf(playerTypes, tn) < 0) continue;
            Vector3 p = m.transform.position;
            log.LogInfo(string.Format("[audit {0}] obj {1} go={2} active={3} enabled={4} pos=({5:F0},{6:F0}) | {7}",
                tag, tn, m.gameObject.name, m.gameObject.activeInHierarchy, m.enabled, p.x, p.y, Fields(m)));
        }
        log.LogInfo("[audit " + tag + "] end");
    }

    // Fields of the object's own class and its bases up to the Unity / framework classes.
    static string Fields(object o)
    {
        StringBuilder sb = new StringBuilder();
        for (Type t = o.GetType(); t != null && t.Assembly.GetName().Name.StartsWith("Assembly-CSharp"); t = t.BaseType)
        {
            FieldInfo[] fs = t.GetFields(F);
            for (int i = 0; i < fs.Length; i++)
            {
                string v;
                try { v = Value(fs[i].GetValue(o)); }
                catch (Exception) { v = "?"; }
                if (v == null) continue;
                if (sb.Length > 0) sb.Append("; ");
                sb.Append(fs[i].Name).Append('=').Append(v);
                if (sb.Length > 6000) { sb.Append(" ..."); return sb.ToString(); }
            }
        }
        return sb.ToString();
    }

    static string Value(object v)
    {
        if (v == null) return "null";
        if (v is float) return ((float)v).ToString("0.###");
        if (v is double) return ((double)v).ToString("0.###");
        if (v is int || v is bool || v is long || v is Enum || v is byte || v is short) return v.ToString();
        if (v is string) { string s = (string)v; return s.Length > 60 ? "\"" + s.Substring(0, 60) + "...\"" : "\"" + s + "\""; }
        if (v is Vector2 || v is Vector3) return v.ToString();
        UnityEngine.Object uo = v as UnityEngine.Object;
        if (uo != null) return uo == null ? "destroyed" : "<" + uo.GetType().Name + " " + uo.name + ">";
        Array a = v as Array;
        if (a != null) return a.GetType().GetElementType().Name + "[" + a.Length + "]";
        System.Collections.ICollection col = v as System.Collections.ICollection;
        if (col != null) return v.GetType().Name + "(" + col.Count + ")";
        return null;  // other objects (delegates, coroutines, nested data): skipped
    }
}
