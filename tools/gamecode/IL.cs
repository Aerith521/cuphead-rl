using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Reflection;
using System.Reflection.Emit;
class IL {
    static string M = @"E:\SteamLibrary\steamapps\common\Cuphead\Cuphead_Data\Managed";
    static Dictionary<short, OpCode> ops = new Dictionary<short, OpCode>();
    static void Main(string[] args) {
        foreach (FieldInfo f in typeof(OpCodes).GetFields(BindingFlags.Public | BindingFlags.Static)) { OpCode o = (OpCode)f.GetValue(null); ops[o.Value] = o; }
        AppDomain.CurrentDomain.AssemblyResolve += (s, e) => { string p = Path.Combine(M, new AssemblyName(e.Name).Name + ".dll"); return File.Exists(p) ? Assembly.LoadFrom(p) : null; };
        Assembly a = Assembly.LoadFrom(Path.Combine(M, "Assembly-CSharp.dll"));
        Type t = a.GetType(args[0]);
        foreach (MethodBase mb in t.GetMethods(BindingFlags.Static | BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.DeclaredOnly).Cast<MethodBase>()
                                .Concat(t.GetConstructors(BindingFlags.Static | BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic)))
            if (mb.Name == args[1]) Run(mb, args.Length > 2);
    }
    static void Run(MethodBase mb, bool raw) {
        byte[] il = mb.GetMethodBody().GetILAsByteArray(); Module mod = mb.Module;
        Console.WriteLine("### " + mb.DeclaringType.FullName + "." + mb.Name + " IL " + il.Length + " bytes");
        var st = new Stack<object>(); int i = 0;
        while (i < il.Length) {
            int at = i; short v = il[i++]; if (v == 0xFE) v = (short)(0xFE00 | il[i++]);
            OpCode op = ops[v]; long iarg = 0; double farg = 0; int size = 0;
            switch (op.OperandType) {
                case OperandType.InlineNone: break;
                case OperandType.ShortInlineBrTarget: case OperandType.ShortInlineI: case OperandType.ShortInlineVar: iarg = (sbyte)il[i]; size = 1; break;
                case OperandType.InlineVar: iarg = BitConverter.ToInt16(il, i); size = 2; break;
                case OperandType.ShortInlineR: farg = BitConverter.ToSingle(il, i); size = 4; break;
                case OperandType.InlineR: farg = BitConverter.ToDouble(il, i); size = 8; break;
                case OperandType.InlineI8: iarg = BitConverter.ToInt64(il, i); size = 8; break;
                case OperandType.InlineSwitch: int n = BitConverter.ToInt32(il, i); size = 4 + 4 * n; break;
                default: iarg = BitConverter.ToInt32(il, i); size = 4; break;
            }
            i += size;
            string nm = op.Name;
            try {
                if (raw) {
                    string s = nm;
                    if (op.OperandType == OperandType.InlineMethod) { MethodBase m = mod.ResolveMethod((int)iarg); s += " " + m.DeclaringType.Name + "::" + m.Name; }
                    else if (op.OperandType == OperandType.InlineField) { FieldInfo f = mod.ResolveField((int)iarg); s += " " + f.DeclaringType.Name + "::" + f.Name; }
                    else if (op.OperandType == OperandType.InlineString) s += " \"" + mod.ResolveString((int)iarg) + "\"";
                    else if (op.OperandType == OperandType.ShortInlineR || op.OperandType == OperandType.InlineR) s += " " + farg;
                    else if (op.OperandType != OperandType.InlineNone) s += " " + iarg;
                    Console.WriteLine(at.ToString("X4") + " " + s);
                    continue;
                }
                if (nm.StartsWith("ldc.i4")) { int k = nm == "ldc.i4.m1" ? -1 : nm.Length == 8 ? nm[7] - '0' : (int)iarg; st.Push(k); }
                else if (nm == "ldc.r4" || nm == "ldc.r8") st.Push((float)farg);
                else if (nm == "ldstr") st.Push("\"" + mod.ResolveString((int)iarg) + "\"");
                else if (nm == "ldnull") st.Push("null");
                else if (nm == "newarr") { int n = (int)st.Pop(); st.Push(new object[n]); }
                else if (nm == "dup") st.Push(st.Peek());
                else if (nm.StartsWith("stelem")) { object val = st.Pop(); int idx = (int)st.Pop(); ((object[])st.Pop())[idx] = val; }
                else if (nm == "ldsfld") st.Push(mod.ResolveField((int)iarg).Name);
                else if (nm == "newobj" || nm == "call" || nm == "callvirt") {
                    MethodBase m = mod.ResolveMethod((int)iarg); var ps = m.GetParameters();
                    var vals = new object[ps.Length]; for (int k = ps.Length - 1; k >= 0; k--) vals[k] = st.Count > 0 ? st.Pop() : "?";
                    if (nm != "newobj" && !m.IsStatic && st.Count > 0) st.Pop();
                    string dn = m.DeclaringType.FullName;
                    string args2 = string.Join(", ", ps.Select((p, k) => p.Name + "=" + Str(vals[k])).ToArray());
                    if (nm == "newobj" && dn.StartsWith("LevelProperties+Saltbaker+")) Console.WriteLine("\n" + m.DeclaringType.Name + "(\n    " + args2.Replace(", ", ",\n    ") + ")");
                    if (nm == "newobj") st.Push(m.DeclaringType.Name + "(" + string.Join(",", vals.Select(Str).ToArray()) + ")");
                    else if (m is MethodInfo && ((MethodInfo)m).ReturnType != typeof(void)) st.Push(m.Name + "(" + string.Join(",", vals.Select(Str).ToArray()) + ")");
                }
                else if (nm.StartsWith("stloc") || nm == "pop" || nm.StartsWith("stfld") || nm.StartsWith("brtrue") || nm.StartsWith("brfalse") || nm == "switch") { if (st.Count > 0) st.Pop(); }
                else if (nm.StartsWith("ldloc") || nm.StartsWith("ldarg")) st.Push(nm);
                else if (nm.StartsWith("ret")) { Console.WriteLine("\n-- ret --"); st.Clear(); }
            } catch (Exception ex) { Console.WriteLine("?? at " + at.ToString("X4") + " " + nm + ": " + ex.Message); st.Clear(); }
        }
    }
    static string Str(object o) { return o is object[] ? "[" + string.Join(", ", ((object[])o).Select(Str).ToArray()) + "]" : o == null ? "null" : o.ToString(); }
}
