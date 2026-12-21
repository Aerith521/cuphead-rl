// Dumps fields/properties/methods (names and signatures only, no code) of selected types
// from a Unity Mono game assembly. Build: csc.exe /out:TypeDump.exe TypeDump.cs
// Usage: TypeDump.exe <ManagedDir> [--asm=Other.dll] <TypeName>...   (prefix "enum:" to list enum values)
using System;
using System.IO;
using System.Linq;
using System.Reflection;

class TypeDump
{
    static string managed;

    static int Main(string[] args)
    {
        if (args.Length < 2) { Console.Error.WriteLine("usage: TypeDump <ManagedDir> <Type>..."); return 1; }
        managed = args[0];
        AppDomain.CurrentDomain.AssemblyResolve += (s, e) =>
        {
            string name = new AssemblyName(e.Name).Name;
            if (name.StartsWith("mscorlib") || name.StartsWith("System") || name.StartsWith("Mono")) return null;
            string p = Path.Combine(managed, name + ".dll");
            return File.Exists(p) ? Assembly.LoadFrom(p) : null;
        };
        string asmName = "Assembly-CSharp.dll";
        int first = 1;
        if (args[1].StartsWith("--asm=")) { asmName = args[1].Substring(6); first = 2; }
        Assembly asm = Assembly.LoadFrom(Path.Combine(managed, asmName));
        Type[] all;
        try { all = asm.GetTypes(); }
        catch (ReflectionTypeLoadException ex) { all = ex.Types.Where(t => t != null).ToArray(); }

        const BindingFlags F = BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.Instance | BindingFlags.Static | BindingFlags.DeclaredOnly;
        foreach (string raw in args.Skip(first))
        {
            bool asEnum = raw.StartsWith("enum:");
            string name = asEnum ? raw.Substring(5) : raw;
            Type t = all.FirstOrDefault(x => x.FullName == name);
            if (t == null) { Console.WriteLine("===== " + name + " (not found)"); continue; }
            string bt = "?";
            try { bt = t.BaseType == null ? "-" : t.BaseType.FullName; } catch { }
            Console.WriteLine("===== " + t.FullName + " : " + bt);
            if (asEnum && t.IsEnum)
            {
                foreach (string n in Enum.GetNames(t))
                    Console.WriteLine("  " + n + "=" + Convert.ToInt64(Enum.Parse(t, n)));
                continue;
            }
            try { foreach (var f in t.GetFields(F)) Console.WriteLine("  F " + (f.IsStatic ? "static " : "") + TN(f.FieldType) + " " + f.Name); } catch (Exception ex) { Console.WriteLine("  ! fields: " + ex.GetType().Name); }
            try { foreach (var p in t.GetProperties(F)) Console.WriteLine("  P " + TN(p.PropertyType) + " " + p.Name); } catch (Exception ex) { Console.WriteLine("  ! props: " + ex.GetType().Name); }
            try
            {
                foreach (var m in t.GetMethods(F))
                {
                    if (m.IsSpecialName) continue;
                    string ps = string.Join(", ", m.GetParameters().Select(p => TN(p.ParameterType) + " " + p.Name).ToArray());
                    Console.WriteLine("  M " + (m.IsStatic ? "static " : "") + TN(m.ReturnType) + " " + m.Name + "(" + ps + ")");
                }
            }
            catch (Exception ex) { Console.WriteLine("  ! methods: " + ex.GetType().Name); }
            try { foreach (var n in t.GetNestedTypes(F)) Console.WriteLine("  N " + n.Name); } catch { }
        }
        return 0;
    }

    static string TN(Type t)
    {
        try
        {
            if (!t.IsGenericType) return t.Name;
            return t.Name.Split('`')[0] + "<" + string.Join(",", t.GetGenericArguments().Select(TN).ToArray()) + ">";
        }
        catch { return "?"; }
    }
}
