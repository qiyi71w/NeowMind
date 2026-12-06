using System.Globalization;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json.Nodes;
using MegaCrit.Sts2.Core.Rooms;
using MegaCrit.Sts2.Core.Runs;
using MegaCrit.Sts2.Core.Saves;
using NeowMind.Protocol;

namespace NeowMind.Host.Session;

/// <summary>
/// 每个房间结束时的状态摘要：游戏这一刻存档会写下的整局状态（用游戏自己的序列化器生成），去掉墙钟时间之后的 SHA-256。
/// 整局状态里有隐藏的东西（各随机流、"?" 房间之后的安排……），所以这份摘要只用于按对局记录重走时核对，
/// 不发给客户端，不进对局记录。一个 UTF-8 文本文件，换行是 LF：
/// <code>
/// neowmind-room-states 1
/// room &lt;第几个房间&gt; &lt;房间种类&gt; act &lt;幕&gt; floor &lt;整局层数&gt; step &lt;已走的模拟步数&gt; &lt;SHA-256&gt;
/// end &lt;结局&gt; act … floor … step … &lt;SHA-256&gt;
/// </code>
/// </summary>
internal sealed class RoomStates
{
    public const string FirstLine = "neowmind-room-states 1";

    // 存档里的墙钟时刻和已用时间（两次运行读到的不同），以及地图上的涂鸦（只是界面上的笔迹，宿主没有）。
    private static readonly string[] WallClockKeys = ["save_time", "start_time", "run_time", "win_time", "map_drawings"];

    private readonly StringBuilder _text = new();
    private readonly string[]? _expected;
    private int _lines;
    private int _rooms;

    /// <param name="expected">重走时给：原来那份摘要的各行，写下每一行时与它核对。</param>
    public RoomStates(string[]? expected)
    {
        _expected = expected;
        Append(FirstLine);
    }

    /// <summary>已经写下的房间行数（不算结尾那一行）。</summary>
    public int Rooms => _rooms;

    /// <summary>一个房间结束了（游戏已经把它从房间栈里退出）。</summary>
    public void Room(RoomType room, RunState run, int steps)
    {
        Append(string.Create(
            CultureInfo.InvariantCulture,
            $"room {_rooms++} {room} act {run.CurrentActIndex} floor {run.TotalFloor} step {steps} {StateSha256()}"));
    }

    /// <summary>一局结束了：最后那个房间随这一局结束。</summary>
    public void End(EndReason reason, RunState run, int steps)
    {
        Append(string.Create(
            CultureInfo.InvariantCulture,
            $"end {RunRecord.EndReasonName(reason)} act {run.CurrentActIndex} floor {run.TotalFloor} step {steps} {StateSha256()}"));
    }

    public byte[] ToBytes()
    {
        if (_expected != null && _lines != _expected.Length)
        {
            throw new HostFailure(ExitCode.ReplayMismatch, $"房间状态摘要在第 {_lines} 行结束，原来那份有 {_expected.Length} 行，下一行是：{_expected[_lines]}");
        }
        return Encoding.UTF8.GetBytes(_text.ToString());
    }

    /// <summary>读一份写好的摘要，拿来核对重走。</summary>
    public static string[] Parse(byte[] bytes)
    {
        string text = Encoding.UTF8.GetString(bytes);
        if (!text.EndsWith('\n'))
        {
            throw new HostFailure(ExitCode.ReplayMismatch, "房间状态摘要不完整：最后一行没有换行。");
        }
        string[] lines = text[..^1].Split('\n');
        if (lines[0] != FirstLine)
        {
            throw new HostFailure(ExitCode.ReplayMismatch, $"不是这个版本的房间状态摘要：第一行是 {lines[0]}，应为 {FirstLine}。");
        }
        return lines;
    }

    private static string StateSha256()
    {
        JsonObject save = JsonNode.Parse(JsonSerializationUtility.ToJson(RunManager.Instance.ToSave(null)))!.AsObject();
        foreach (string key in WallClockKeys)
        {
            save.Remove(key);
        }
        return Convert.ToHexStringLower(SHA256.HashData(Encoding.UTF8.GetBytes(save.ToJsonString())));
    }

    private void Append(string line)
    {
        if (_expected != null)
        {
            if (_lines >= _expected.Length)
            {
                throw new HostFailure(ExitCode.ReplayMismatch, $"原来的房间状态摘要只有 {_expected.Length} 行，重走多出一行：{line}");
            }
            if (!string.Equals(_expected[_lines], line, StringComparison.Ordinal))
            {
                throw new HostFailure(ExitCode.ReplayMismatch, $"房间状态摘要第 {_lines + 1} 行不同。\n  原来：{_expected[_lines]}\n  重走：{line}");
            }
        }
        _text.Append(line).Append('\n');
        _lines++;
    }
}
