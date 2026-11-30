using System.Buffers.Binary;
using System.Net.Sockets;

namespace NeowMind.Protocol;

/// <summary>
/// 一条 Unix 域套接字连接上的消息收发。每个宿主一条连接；收的一方阻塞在读上，不轮询。
/// 每条消息是 16 字节的消息头加定长的载荷，载荷长度写在头里。
/// </summary>
public sealed class Channel : IDisposable
{
    private readonly Socket _socket;
    private readonly byte[] _header = new byte[Wire.HeaderBytes];
    private byte[] _sendBuffer = new byte[Wire.HeaderBytes + 4096];
    private uint _sent;
    private uint _received;

    public Channel(Socket socket)
    {
        _socket = socket;
    }

    /// <summary>连到对端正在监听的套接字路径。</summary>
    public static Channel Connect(string path)
    {
        Socket socket = new(AddressFamily.Unix, SocketType.Stream, ProtocolType.Unspecified);
        try
        {
            socket.Connect(new UnixDomainSocketEndPoint(path));
        }
        catch
        {
            socket.Dispose();
            throw;
        }
        return new Channel(socket);
    }

    public void Send(MessageType type, ReadOnlySpan<byte> payload)
    {
        int total = Wire.HeaderBytes + payload.Length;
        if (_sendBuffer.Length < total)
        {
            _sendBuffer = new byte[total];
        }
        Span<byte> message = _sendBuffer.AsSpan(0, total);
        BinaryPrimitives.WriteUInt32LittleEndian(message, Wire.Magic);
        BinaryPrimitives.WriteUInt16LittleEndian(message[4..], Wire.FormatVersion);
        BinaryPrimitives.WriteUInt16LittleEndian(message[6..], (ushort)type);
        BinaryPrimitives.WriteUInt32LittleEndian(message[8..], (uint)payload.Length);
        BinaryPrimitives.WriteUInt32LittleEndian(message[12..], _sent++);
        payload.CopyTo(message[Wire.HeaderBytes..]);
        while (!message.IsEmpty)
        {
            message = message[_socket.Send(message)..];
        }
    }

    /// <summary>
    /// 读下一条消息的头。对端在两条消息之间关了连接时返回 null；
    /// 魔数、格式版本或序号不对时抛 <see cref="InvalidDataException" />。
    /// </summary>
    public (MessageType Type, int PayloadBytes)? ReceiveHeader()
    {
        if (!Fill(_header, allowEndOfStream: true))
        {
            return null;
        }
        uint magic = BinaryPrimitives.ReadUInt32LittleEndian(_header);
        ushort version = BinaryPrimitives.ReadUInt16LittleEndian(_header.AsSpan(4));
        ushort type = BinaryPrimitives.ReadUInt16LittleEndian(_header.AsSpan(6));
        uint length = BinaryPrimitives.ReadUInt32LittleEndian(_header.AsSpan(8));
        uint sequence = BinaryPrimitives.ReadUInt32LittleEndian(_header.AsSpan(12));
        if (magic != Wire.Magic)
        {
            throw new InvalidDataException($"消息头的魔数是 0x{magic:X8}，应为 0x{Wire.Magic:X8}。");
        }
        if (version != Wire.FormatVersion)
        {
            throw new InvalidDataException($"对端的格式版本是 {version}，这一侧是 {Wire.FormatVersion}。");
        }
        if (sequence != _received)
        {
            throw new InvalidDataException($"消息序号是 {sequence}，应为 {_received}。");
        }
        _received++;
        return ((MessageType)type, checked((int)length));
    }

    /// <summary>读一条指定种类、指定长度的消息的载荷；种类或长度不符，或连接断了，都抛异常。</summary>
    public void Receive(MessageType expected, Span<byte> payload)
    {
        (MessageType Type, int PayloadBytes) header = ReceiveHeader() ?? throw new EndOfStreamException("对端关了连接。");
        if (header.Type != expected || header.PayloadBytes != payload.Length)
        {
            throw new InvalidDataException($"收到 {header.Type}（{header.PayloadBytes} 字节），等的是 {expected}（{payload.Length} 字节）。");
        }
        ReceivePayload(payload);
    }

    public void ReceivePayload(Span<byte> payload)
    {
        Fill(payload, allowEndOfStream: false);
    }

    public void Dispose()
    {
        _socket.Dispose();
    }

    private bool Fill(Span<byte> destination, bool allowEndOfStream)
    {
        int filled = 0;
        while (filled < destination.Length)
        {
            int read = _socket.Receive(destination[filled..]);
            if (read == 0)
            {
                if (filled == 0 && allowEndOfStream)
                {
                    return false;
                }
                throw new EndOfStreamException("对端在一条消息中途关了连接。");
            }
            filled += read;
        }
        return true;
    }
}

/// <summary>客户端一侧：在一个套接字路径上监听，等宿主连上来。</summary>
public sealed class ChannelListener : IDisposable
{
    private readonly Socket _socket;

    public ChannelListener(string path)
    {
        Path = path;
        File.Delete(path);
        _socket = new Socket(AddressFamily.Unix, SocketType.Stream, ProtocolType.Unspecified);
        _socket.Bind(new UnixDomainSocketEndPoint(path));
        _socket.Listen(1);
    }

    public string Path { get; }

    public Channel Accept()
    {
        return new Channel(_socket.Accept());
    }

    public void Dispose()
    {
        _socket.Dispose();
        File.Delete(Path);
    }
}
