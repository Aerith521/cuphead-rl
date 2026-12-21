using System;
using System.Collections;
using System.IO;
using System.Linq;
using System.Reflection;
class Dump {
    static string M = @"E:\SteamLibrary\steamapps\common\Cuphead\Cuphead_Data\Managed";
    const BindingFlags F = BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.DeclaredOnly;
    static void Main(string[] args) {
        AppDomain.CurrentDomain.AssemblyResolve += (s, e) => {
            string p = Path.Combine(M, new AssemblyName(e.Name).Name + ".dll");
            return File.Exists(p) ? Assembly.LoadFrom(p) : null;
        };
        Assembly a = Assembly.LoadFrom(Path.Combine(M, "Assembly-CSharp.dll"));
        Type[] ts;
        try { ts = a.GetTypes(); } catch (ReflectionTypeLoadException ex) { ts = ex.Types.Where(t => t != null).ToArray(); }
        string mode = args.Length > 0 ? args[0] : "types";
        if (mode == "types") {
            foreach (Type t in ts.Where(t => t.FullName.Contains("Saltbaker")).OrderBy(t => t.FullName)) {
                Console.WriteLine("== " + t.FullName + " : " + (t.BaseType == null ? "" : t.BaseType.Name));
                foreach (FieldInfo f in t.GetFields(F)) Console.WriteLine("   f " + f.FieldType.Name + " " + f.Name);
                foreach (MethodInfo m in t.GetMethods(F)) Console.WriteLine("   m " + m.Name + "(" + string.Join(",", m.GetParameters().Select(p => p.ParameterType.Name).ToArray()) + ")");
            }
        } else {
            Type lp = ts.First(t => t.FullName == "LevelProperties+Saltbaker");
            foreach (MethodInfo m in lp.GetMethods(BindingFlags.Static | BindingFlags.Public | BindingFlags.NonPublic))
                Console.WriteLine("static " + m.Name + "(" + string.Join(",", m.GetParameters().Select(p => p.ParameterType.FullName).ToArray()) + ") -> " + m.ReturnType.Name);
            MethodInfo gm = lp.GetMethod("GetMode", BindingFlags.Static | BindingFlags.Public | BindingFlags.NonPublic);
            Type modeT = gm.GetParameters()[0].ParameterType;
            foreach (object md in Enum.GetValues(modeT)) {
                Console.WriteLine("\n######## mode " + md);
                object o;
                try { o = gm.Invoke(null, new object[] { md }); } catch (Exception ex) { Console.WriteLine("  failed: " + (ex.InnerException ?? ex).Message); continue; }
                Show(o, "  ", 0);
            }
        }
    }
    static void Show(object o, string ind, int depth) {
        if (o == null) { Console.WriteLine(ind + "null"); return; }
        if (depth > 7) return;
        Type t = o.GetType();
        for (Type b = t; b != null && b != typeof(object); b = b.BaseType) {
            foreach (FieldInfo f in b.GetFields(F)) {
                object v; try { v = f.GetValue(o); } catch { continue; }
                if (v == null || v is string || v.GetType().IsPrimitive || v.GetType().IsEnum) { Console.WriteLine(ind + f.Name + " = " + Fmt(v)); continue; }
                if (v is Array) {
                    Array arr = (Array)v;
                    bool simple = arr.Length == 0 || arr.GetValue(0) == null || arr.GetValue(0) is string || arr.GetValue(0).GetType().IsPrimitive || arr.GetValue(0).GetType().IsEnum;
                    if (simple) { Console.WriteLine(ind + f.Name + " = [" + string.Join(", ", arr.Cast<object>().Select(Fmt).ToArray()) + "]"); continue; }
                    Console.WriteLine(ind + f.Name + " [" + arr.Length + "]:");
                    for (int i = 0; i < arr.Length; i++) { Console.WriteLine(ind + "  [" + i + "] " + arr.GetValue(i).GetType().Name); Show(arr.GetValue(i), ind + "    ", depth + 1); }
                    continue;
                }
                if (v is IList) {
                    IList l = (IList)v; Console.WriteLine(ind + f.Name + " list[" + l.Count + "]:");
                    for (int i = 0; i < l.Count; i++) { Console.WriteLine(ind + "  [" + i + "] " + (l[i] == null ? "null" : l[i].GetType().Name)); Show(l[i], ind + "    ", depth + 1); }
                    continue;
                }
                string tn = v.GetType().Name;
                if (tn == "MinMax" || v.GetType().IsValueType) { Console.WriteLine(ind + f.Name + " = " + ValStr(v)); continue; }
                if (tn.Contains("Delegate") || v is Delegate || tn == "Saltbaker" && depth > 0) continue;
                Console.WriteLine(ind + f.Name + " (" + tn + "):");
                Show(v, ind + "  ", depth + 1);
            }
        }
    }
    static string ValStr(object v) {
        var fs = v.GetType().GetFields(BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic);
        return "{" + string.Join(", ", fs.Select(f => f.Name + "=" + Fmt(f.GetValue(v))).ToArray()) + "}";
    }
    static string Fmt(object v) { return v == null ? "null" : v is string ? "\"" + v + "\"" : v.ToString(); }
}
