// Demo overlay (v0.3.3): outlines over the game showing exactly what the policy observes - the hazards,
// solids and targets in the observation (nearest first, as many as it gets) and the player's position.
// Toggle with F10, or from a client with CONFIG arg0 bit3 (play_policy.py --boxes). Drawn only while the
// game renders; reads the last observation while a client is connected, builds one per frame otherwise.
//   red    boss body / enemy contact        orange  enemy projectile
//   pink   parryable (pink) enemy object    cyan    own Crackshot EX shot that can be parried now
//   green  floor / wall / ceiling           lime    platform (dashed: can drop through)
//   yellow something to shoot (target)      white   player
using System;
using UnityEngine;

public static class Overlay
{
    public static bool On;
    static Texture2D tex;
    static GUIStyle style;
    static int builtFrame = -1;

    static readonly Color Red = new Color(1f, 0.15f, 0.15f);
    static readonly Color Orange = new Color(1f, 0.6f, 0.1f);
    static readonly Color Pink = new Color(1f, 0.35f, 0.85f);
    static readonly Color Cyan = new Color(0.2f, 0.95f, 1f);
    static readonly Color Green = new Color(0.2f, 0.85f, 0.3f);
    static readonly Color Lime = new Color(0.7f, 1f, 0.3f);
    static readonly Color Yellow = new Color(1f, 0.95f, 0.2f);

    public static void Draw(bool build)
    {
        if (!On || Event.current.type != EventType.Repaint || Level.Current == null) return;
        Camera cam = null;
        CupheadLevelCamera lc = CupheadLevelCamera.Current;
        if (lc != null) cam = lc.GetComponent<Camera>();
        if (cam == null) cam = Camera.main;
        if (cam == null) return;
        float[] o;
        if (build && builtFrame != Time.frameCount)
        {
            o = StateReader.Build();
            builtFrame = Time.frameCount;
        }
        else o = StateReader.Last;
        if (tex == null)
        {
            tex = new Texture2D(1, 1);
            tex.SetPixel(0, 0, Color.white);
            tex.Apply();
        }
        if (style == null)
        {
            style = new GUIStyle(GUI.skin.label);
            style.fontSize = 13;
            style.fontStyle = FontStyle.Bold;
        }
        Color keep = GUI.color;

        int n = Math.Min((int)o[Proto.I_N_SOLID], Proto.MAX_SOLID);
        for (int k = 0; k < n; k++)
        {
            int b = Proto.SOLID0 + k * Proto.SOLID_DIM;
            float kind = o[b + 4];
            bool platform = kind >= 4f;
            Box(cam, o[b], o[b + 1], o[b + 2], o[b + 3], platform ? Lime : Green, null, kind == 5f);
        }
        n = Math.Min((int)o[Proto.I_N_TARGET], Proto.MAX_TARGET);
        for (int k = 0; k < n; k++)
        {
            int b = Proto.TARGET0 + k * Proto.TARGET_DIM;
            Box(cam, o[b], o[b + 1], o[b + 2], o[b + 3], Yellow, "target", false);
        }
        n = Math.Min((int)o[Proto.I_N_HAZ], Proto.MAX_HAZ);
        for (int k = 0; k < n; k++)
        {
            int b = Proto.HEADER + k * Proto.HAZ_DIM;
            float type = o[b + 4];
            bool parry = o[b + 5] > 0f;
            Color c; string label;
            if (type == 4f) { c = Cyan; label = "EX (parry me)"; }
            else if (type == 3f || parry) { c = Pink; label = "pink"; }
            else if (type == 2f) { c = Orange; label = null; }
            else { c = Red; label = "enemy"; }
            Box(cam, o[b], o[b + 1], o[b + 2], o[b + 3], c, label, false);
        }
        // the observation's player position is the feet; outline the player's own collider instead
        AbstractPlayerController pl = PlayerManager.GetPlayer(PlayerId.PlayerOne);
        Collider2D pcol = pl == null ? null : pl.GetComponent<Collider2D>();
        if (pcol != null)
        {
            Bounds pb = pcol.bounds;
            Box(cam, pb.center.x, pb.center.y, pb.size.x, pb.size.y, Color.white, "player", false);
        }
        else Box(cam, o[Proto.I_P_X], o[Proto.I_P_Y] + 50f, 70f, 100f, Color.white, "player", false);
        GUI.color = Color.white;
        GUI.Label(new Rect(10, 10, 700, 22), string.Format(
            "RL view  hazards {0}  solids {1}  targets {2}  stage {3}  parries {4}  (F10 hides)",
            (int)o[Proto.I_N_HAZ], (int)o[Proto.I_N_SOLID], (int)o[Proto.I_N_TARGET],
            (int)o[Proto.I_STAGE_ORD] + 1, (int)o[Proto.I_N_PARRIES]), style);
        GUI.color = keep;
    }

    // world-space box (centre x, y; size w, h) as an outline; viewport coordinates, so it works whatever
    // resolution the camera renders at
    static void Box(Camera cam, float x, float y, float w, float h, Color c, string label, bool dashed)
    {
        Vector3 a = cam.WorldToViewportPoint(new Vector3(x - w / 2f, y - h / 2f, 0f));
        Vector3 z = cam.WorldToViewportPoint(new Vector3(x + w / 2f, y + h / 2f, 0f));
        float sw = Screen.width, sh = Screen.height;
        float left = Mathf.Clamp(Mathf.Min(a.x, z.x) * sw, -10f, sw + 10f);
        float right = Mathf.Clamp(Mathf.Max(a.x, z.x) * sw, -10f, sw + 10f);
        float top = Mathf.Clamp(sh - Mathf.Max(a.y, z.y) * sh, -10f, sh + 10f);
        float bottom = Mathf.Clamp(sh - Mathf.Min(a.y, z.y) * sh, -10f, sh + 10f);
        if (right - left < 1f || bottom - top < 1f) return;
        GUI.color = c;
        const float t = 2f;
        if (dashed)
        {
            for (float s = left; s < right; s += 16f)
            {
                float len = Mathf.Min(8f, right - s);
                GUI.DrawTexture(new Rect(s, top, len, t), tex);
                GUI.DrawTexture(new Rect(s, bottom - t, len, t), tex);
            }
        }
        else
        {
            GUI.DrawTexture(new Rect(left, top, right - left, t), tex);
            GUI.DrawTexture(new Rect(left, bottom - t, right - left, t), tex);
        }
        GUI.DrawTexture(new Rect(left, top, t, bottom - top), tex);
        GUI.DrawTexture(new Rect(right - t, top, t, bottom - top), tex);
        if (label != null) GUI.Label(new Rect(left + 3f, top - 18f, 160f, 20f), label, style);
    }
}
