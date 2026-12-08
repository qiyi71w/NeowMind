using System.Reflection;
using System.Runtime.ExceptionServices;
using System.Runtime.InteropServices;
using System.Text;
using Godot.NativeInterop;

namespace NeowMind.Host.Engine;

/// <summary>
/// 引擎函数表。GodotSharp 经一张非托管函数指针表调引擎，这张表平时由引擎交给
/// <c>NativeFuncs.Initialize</c>；没有引擎时由宿主自己填。
///
/// 填法只有两种：少数几项给真实现（字符串、内部化的名字、方法绑定查询、延迟调用），
/// 其余每一项都指向一个报出自己名字后结束进程的出口（<see cref="EngineFault" />）。
/// 引擎对象不模拟：方法绑定查得到（否则包装类的静态构造会失败），但真去调用就结束进程；
/// 引擎单例取不到，调用点同样结束进程。
/// </summary>
internal static unsafe class EngineTable
{
    private static readonly List<Delegate> KeptAlive = [];
    private static readonly Dictionary<string, nint> InternedNames = new(StringComparer.Ordinal);
    private static readonly List<string> MethodBinds = [];
    private static string[] _slotNames = [];
    private static bool _installed;

    public static int SlotCount => _slotNames.Length;

    /// <summary>有真实现的入口，按名字的序数排序。</summary>
    public static IReadOnlyList<string> ImplementedSlots { get; private set; } = [];

    /// <summary>延迟调用投到哪里。引擎会在下一次空闲时执行；这里投进宿主的同步上下文，按投递顺序执行。</summary>
    public static SynchronizationContext? DeferredCalls { get; set; }

    public static void Install()
    {
        if (_installed)
        {
            throw new InvalidOperationException("引擎函数表只能装一次。");
        }
        _installed = true;

        Type callbacks = typeof(NativeFuncs).GetNestedType("UnmanagedCallbacks", BindingFlags.NonPublic)
            ?? throw new InvalidOperationException("找不到 NativeFuncs.UnmanagedCallbacks。");
        _slotNames = callbacks
            .GetFields(BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic)
            .OrderBy(field => field.MetadataToken)
            .Select(field => field.Name)
            .ToArray();

        nint* table = (nint*)NativeMemory.AllocZeroed((nuint)_slotNames.Length, (nuint)sizeof(nint));
        for (int i = 0; i < _slotNames.Length; i++)
        {
            string name = _slotNames[i];
            // 调用方按各自的签名传参；这个出口不读参数、不返回，所以一种签名够用。
            Action exit = () => EngineFault.Exit(name);
            KeptAlive.Add(exit);
            table[i] = Marshal.GetFunctionPointerForDelegate(exit);
        }

        Dictionary<string, nint> implemented = new(StringComparer.Ordinal)
        {
            ["godotsharp_string_new_with_utf16_chars"] = (nint)(delegate* unmanaged<nint*, char*, void>)&StringNewWithUtf16Chars,
            ["godotsharp_string_destroy"] = (nint)(delegate* unmanaged<nint*, void>)&StringDestroy,
            ["godotsharp_string_name_new_from_string"] = (nint)(delegate* unmanaged<nint*, nint*, void>)&StringNameNewFromString,
            ["godotsharp_string_name_as_string"] = (nint)(delegate* unmanaged<nint*, nint*, void>)&StringNameAsString,
            ["godotsharp_method_bind_get_method"] = (nint)(delegate* unmanaged<nint*, nint*, nint>)&MethodBindGet,
            ["godotsharp_method_bind_get_method_with_compatibility"] = (nint)(delegate* unmanaged<nint*, nint*, ulong, nint>)&MethodBindGetWithCompatibility,
            ["godotsharp_method_bind_ptrcall"] = (nint)(delegate* unmanaged<nint, nint, void**, void*, void>)&MethodBindPtrCall,
            ["godotsharp_get_class_constructor"] = (nint)(delegate* unmanaged<nint*, nint>)&GetClassConstructor,
            ["godotsharp_callable_new_with_delegate"] = (nint)(delegate* unmanaged<nint, nint, nint, nint*, void>)&CallableNewWithDelegate,
            ["godotsharp_callable_call_deferred"] = (nint)(delegate* unmanaged<nint*, nint**, int, void>)&CallableCallDeferred,
            ["godotsharp_callable_destroy"] = (nint)(delegate* unmanaged<nint*, void>)&CallableDestroy,
            ["godotsharp_dictionary_new"] = (nint)(delegate* unmanaged<nint*, void>)&DictionaryNew,
            ["godotsharp_dictionary_set_typed"] = (nint)(delegate* unmanaged<nint*, uint, nint*, nint*, uint, nint*, nint*, void>)&DictionarySetTyped,
            ["godotsharp_dictionary_contains_key"] = (nint)(delegate* unmanaged<nint*, VariantLayout*, byte>)&DictionaryContainsKey,
            ["godotsharp_dictionary_try_get_value"] = (nint)(delegate* unmanaged<nint*, VariantLayout*, VariantLayout*, byte>)&DictionaryTryGetValue,
            ["godotsharp_variant_destroy"] = (nint)(delegate* unmanaged<VariantLayout*, void>)&VariantDestroy,
        };
        foreach ((string name, nint function) in implemented)
        {
            int index = Array.IndexOf(_slotNames, name);
            if (index < 0)
            {
                throw new InvalidOperationException($"引擎函数表里没有 {name}。");
            }
            table[index] = function;
        }
        ImplementedSlots = implemented.Keys.Order(StringComparer.Ordinal).ToArray();

        NativeFuncs.Initialize((nint)table, _slotNames.Length * sizeof(nint));
    }

    // 引擎的字符串是一个指针，指向以 0 结尾的 UTF-32 缓冲区；元素个数（含结尾的 0）以 64 位整数放在缓冲区之前。
    private const int StringHeaderBytes = 16;

    private static nint AllocString(string value)
    {
        int byteCount = Encoding.UTF32.GetByteCount(value);
        byte* block = (byte*)NativeMemory.AllocZeroed((nuint)(StringHeaderBytes + byteCount + sizeof(uint)));
        byte* buffer = block + StringHeaderBytes;
        *(long*)(buffer - sizeof(long)) = byteCount / sizeof(uint) + 1;
        Encoding.UTF32.GetBytes(value, new Span<byte>(buffer, byteCount));
        return (nint)buffer;
    }

    private static string ReadString(nint buffer)
    {
        if (buffer == 0)
        {
            return string.Empty;
        }
        long count = *(long*)(buffer - sizeof(long));
        return count <= 1 ? string.Empty : Encoding.UTF32.GetString((byte*)buffer, checked((int)(count - 1) * sizeof(uint)));
    }

    [UnmanagedCallersOnly]
    private static void StringNewWithUtf16Chars(nint* destination, char* contents)
    {
        *destination = AllocString(new string(contents));
    }

    [UnmanagedCallersOnly]
    private static void StringDestroy(nint* self)
    {
        if (*self != 0)
        {
            NativeMemory.Free((byte*)*self - StringHeaderBytes);
            *self = 0;
        }
    }

    // 内部化的名字是一个句柄：相同的字符串必须得到同一个指针。句柄不释放。
    [UnmanagedCallersOnly]
    private static void StringNameNewFromString(nint* destination, nint* source)
    {
        string value = ReadString(*source);
        if (!InternedNames.TryGetValue(value, out nint handle))
        {
            handle = AllocString(value);
            InternedNames[value] = handle;
        }
        *destination = handle;
    }

    [UnmanagedCallersOnly]
    private static void StringNameAsString(nint* destination, nint* name)
    {
        *destination = AllocString(ReadString(*name));
    }

    // 方法绑定按"序号 + 1"发出去：非空，并且之后能说出是哪个方法。
    private static nint RegisterMethodBind(nint* className, nint* methodName)
    {
        MethodBinds.Add(ReadString(*className) + "." + ReadString(*methodName));
        return MethodBinds.Count;
    }

    [UnmanagedCallersOnly]
    private static nint MethodBindGet(nint* className, nint* methodName)
    {
        return RegisterMethodBind(className, methodName);
    }

    [UnmanagedCallersOnly]
    private static nint MethodBindGetWithCompatibility(nint* className, nint* methodName, ulong hash)
    {
        return RegisterMethodBind(className, methodName);
    }

    [UnmanagedCallersOnly]
    private static void MethodBindPtrCall(nint method, nint instance, void** arguments, void* result)
    {
        string name = method >= 1 && method <= MethodBinds.Count ? MethodBinds[(int)method - 1] : $"<未知的方法绑定 {method}>";
        EngineFault.Exit($"引擎方法 {name}（{(result == null ? "无返回值" : "有返回值")}）");
    }

    [UnmanagedCallersOnly]
    private static nint GetClassConstructor(nint* className)
    {
        string name = ReadString(*className);
        Action exit = () => EngineFault.Exit($"引擎对象 {name} 的构造");
        KeptAlive.Add(exit);
        return Marshal.GetFunctionPointerForDelegate(exit);
    }

    // 由委托建的可调用对象占两个指针宽：第一个是方法名（这里留空），第二个是委托的 GC 句柄。
    [UnmanagedCallersOnly]
    private static void CallableNewWithDelegate(nint delegateHandle, nint trampoline, nint target, nint* callable)
    {
        callable[0] = 0;
        callable[1] = delegateHandle;
    }

    // 游戏投递的延迟调用都由 Callable.From 用无参委托建成：Action，或者有返回值的 Func<T>（例如 GameAction.Cancel
    // 用 () => TrySetCanceled()）。引擎调它时丢掉返回值，这里也一样。
    [UnmanagedCallersOnly]
    private static void CallableCallDeferred(nint* callable, nint** arguments, int argumentCount)
    {
        if (argumentCount != 0 || callable[1] == 0 || GCHandle.FromIntPtr(callable[1]).Target is not Delegate target || target.Method.GetParameters().Length != 0 || DeferredCalls == null)
        {
            EngineFault.Exit("带参数或不是由无参委托建的延迟调用");
            return;
        }
        // 句柄在这次调用返回后就由调用方释放，所以这里取出委托本身再投递。
        DeferredCalls.Post(static state => InvokeDeferred((Delegate)state!), target);
    }

    private static void InvokeDeferred(Delegate target)
    {
        if (target is Action action)
        {
            action();
            return;
        }
        try
        {
            target.DynamicInvoke();
        }
        catch (TargetInvocationException wrapped) when (wrapped.InnerException != null)
        {
            // 委托自己抛的异常原样抛出，和 Action 那一路一样，不带反射包的一层。
            ExceptionDispatchInfo.Throw(wrapped.InnerException);
        }
    }

    [UnmanagedCallersOnly]
    private static void CallableDestroy(nint* callable)
    {
        if (callable[1] != 0)
        {
            Godot.CustomGCHandle.Free(GCHandle.FromIntPtr(callable[1]));
            callable[1] = 0;
        }
    }

    // 引擎的字典在宿主里只有"空字典"这一种：建得出来、查得到"没有这个键"，
    // 而往里写的入口都没有实现，一写进程就退出，所以它不可能变成非空。
    // 游戏里用到它的是命令行参数表，宿主的命令行参数恒为空。
    [UnmanagedCallersOnly]
    private static void DictionaryNew(nint* destination)
    {
        *destination = (nint)NativeMemory.AllocZeroed(16);
    }

    [UnmanagedCallersOnly]
    private static void DictionarySetTyped(nint* self, uint keyType, nint* keyClassName, nint* keyScript, uint valueType, nint* valueClassName, nint* valueScript)
    {
    }

    [UnmanagedCallersOnly]
    private static byte DictionaryContainsKey(nint* self, VariantLayout* key)
    {
        return 0;
    }

    [UnmanagedCallersOnly]
    private static byte DictionaryTryGetValue(nint* self, VariantLayout* key, VariantLayout* value)
    {
        *value = default;
        return 0;
    }

    /// <summary>引擎变体的内存布局：类型占开头四个字节，数据从第八个字节起占十六个字节。</summary>
    [StructLayout(LayoutKind.Explicit, Size = 24)]
    private struct VariantLayout
    {
        public const int Nil = 0;
        public const int Bool = 1;
        public const int Int = 2;
        public const int Float = 3;
        public const int String = 4;

        [FieldOffset(0)]
        public int Type;

        [FieldOffset(8)]
        public nint Pointer;
    }

    [UnmanagedCallersOnly]
    private static void VariantDestroy(VariantLayout* self)
    {
        switch (self->Type)
        {
            case VariantLayout.Nil or VariantLayout.Bool or VariantLayout.Int or VariantLayout.Float:
                break;
            case VariantLayout.String:
                if (self->Pointer != 0)
                {
                    NativeMemory.Free((byte*)self->Pointer - StringHeaderBytes);
                }
                break;
            default:
                EngineFault.Exit($"释放类型为 {self->Type} 的引擎变体");
                return;
        }
        *self = default;
    }
}
