using System.Buffers;
using System.Diagnostics;
using System.IO.Compression;
using System.Text.Encodings.Web;
using System.Text.Json;

namespace NeowMind.Recorder;

/// <summary>
/// 对拍记录的事件流：<c>events.jsonl.gz</c>，每个事件一行 JSON。
/// </summary>
/// <remarks>
/// 每写完一行就做一次同步刷新，游戏中途崩溃时已写的行仍能解压读出。
/// 一个事件要么整行写出，要么不写：内容先写进缓冲区，写完整了才进文件。
/// </remarks>
internal sealed class RecordWriter : IDisposable
{
    public const string EventsFile = "events.jsonl.gz";

    private readonly FileStream _file;
    private readonly GZipStream _gzip;
    private readonly ArrayBufferWriter<byte> _buffer = new(1 << 16);
    private readonly Utf8JsonWriter _json;
    private readonly Stopwatch _clock = Stopwatch.StartNew();
    private long _seq;

    public RecordWriter(string directory)
    {
        Directory = directory;
        System.IO.Directory.CreateDirectory(directory);
        // 新文件：同一个记录目录不续写，避免两次启动的记录混在一起。
        _file = new FileStream(Path.Combine(directory, EventsFile), FileMode.CreateNew, FileAccess.Write, FileShare.Read);
        _gzip = new GZipStream(_file, CompressionLevel.Optimal);
        _json = new Utf8JsonWriter(_buffer, new JsonWriterOptions { Encoder = JavaScriptEncoder.UnsafeRelaxedJsonEscaping });
    }

    public string Directory { get; }

    /// <summary>写一个事件。<paramref name="body" /> 往对象里写本事件的字段；它抛出时这一行不写。</summary>
    public void Write(string kind, Action<Utf8JsonWriter> body)
    {
        _buffer.Clear();
        _json.Reset(_buffer);
        _json.WriteStartObject();
        _json.WriteNumber("seq", _seq);
        _json.WriteString("kind", kind);
        // 启动以来的毫秒数，只用来看先后和用时，不是规则状态。
        _json.WriteNumber("ms", _clock.ElapsedMilliseconds);
        body(_json);
        _json.WriteEndObject();
        _json.Flush();
        _gzip.Write(_buffer.WrittenSpan);
        _gzip.WriteByte((byte)'\n');
        _gzip.Flush();
        _seq++;
    }

    public void Dispose()
    {
        _gzip.Dispose();
        _file.Dispose();
        _json.Dispose();
    }
}
