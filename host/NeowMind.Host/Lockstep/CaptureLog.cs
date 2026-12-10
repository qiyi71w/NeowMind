using System.Buffers;
using System.Text.Encodings.Web;
using System.Text.Json;

namespace NeowMind.Host.Lockstep;

/// <summary>
/// 宿主一侧的私有比对输入：一行一个事件的 JSON，信封与对拍记录相同（<c>seq</c>、<c>kind</c>），只是没有时间。
/// 事件的内容由与记录 mod 同一份采集代码写。它含隐藏状态，只给比对程序读，不进训练帧、评测输入和对局记录。
/// </summary>
internal sealed class CaptureLog : IDisposable
{
    private readonly FileStream _file;
    private readonly ArrayBufferWriter<byte> _buffer = new(1 << 16);
    private readonly Utf8JsonWriter _json;
    private long _seq;

    /// <param name="file">已打开、截断好的文件（见 <see cref="LockstepOutputs" />）；随这份记录一起关掉。</param>
    public CaptureLog(FileStream file)
    {
        _file = file;
        _json = new Utf8JsonWriter(_buffer, new JsonWriterOptions { Encoder = JavaScriptEncoder.UnsafeRelaxedJsonEscaping });
    }

    /// <summary>写一个事件，写完一整行就落盘：宿主中途出错退出时已写的事件仍完整。</summary>
    public void Write(string kind, Action<Utf8JsonWriter> body)
    {
        _buffer.Clear();
        _json.Reset(_buffer);
        _json.WriteStartObject();
        _json.WriteNumber("seq", _seq);
        _json.WriteString("kind", kind);
        body(_json);
        _json.WriteEndObject();
        _json.Flush();
        _file.Write(_buffer.WrittenSpan);
        _file.WriteByte((byte)'\n');
        _file.Flush();
        _seq++;
    }

    public void Dispose()
    {
        _json.Dispose();
        _file.Dispose();
    }
}
