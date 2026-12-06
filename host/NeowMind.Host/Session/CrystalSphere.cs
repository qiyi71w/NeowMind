using System.Security.Cryptography;
using MegaCrit.Sts2.Core.Events.Custom.CrystalSphereEvent;
using ToolType = MegaCrit.Sts2.Core.Events.Custom.CrystalSphereEvent.CrystalSphereMinigame.CrystalSphereToolType;

namespace NeowMind.Host.Session;

/// <summary>Crystal Sphere 小游戏里的一次点击：用哪种工具点哪一格。</summary>
internal readonly record struct CrystalSphereMove(ToolType Tool, int X, int Y)
{
    public string Label => $"crystal_sphere {Tool} {X},{Y}";
}

/// <summary>
/// 训练和评测里代打 Crystal Sphere 小游戏的规则：确定、只看哪些格子还被遮着，不读格子下面藏着什么。
/// 每次都用大的那种工具（点一格揭开它和周围八格，和小工具一样只用掉一次占卜）；点哪一格：在还被遮着的格子里
/// （原版界面上揭开了的格子点不了），以它为中心的三乘三里还被遮着的格子最多，一样多时取 X 小的，再一样取 Y 小的。
/// 占卜次数（3 或 6）远少于盘面上的格子，用完之前总有遮着的格子可点。
/// </summary>
internal static class CrystalSphereRule
{
    public static CrystalSphereMove Next(CrystalSphereMinigame game)
    {
        CrystalSphereCell[,] cells = game.cells;
        int width = cells.GetLength(0);
        int height = cells.GetLength(1);
        int bestX = 0;
        int bestY = 0;
        int best = -1;
        for (int x = 0; x < width; x++)
        {
            for (int y = 0; y < height; y++)
            {
                if (!cells[x, y].IsHidden)
                {
                    continue;
                }
                int hidden = 0;
                for (int dx = Math.Max(0, x - 1); dx <= Math.Min(width - 1, x + 1); dx++)
                {
                    for (int dy = Math.Max(0, y - 1); dy <= Math.Min(height - 1, y + 1); dy++)
                    {
                        hidden += cells[dx, dy].IsHidden ? 1 : 0;
                    }
                }
                if (hidden > best)
                {
                    (best, bestX, bestY) = (hidden, x, y);
                }
            }
        }
        return new CrystalSphereMove(ToolType.Big, bestX, bestY);
    }

    /// <summary>
    /// 玩家点之前看得到的盘面：还剩几次、当前的工具、每一格遮没遮着（按 X、再按 Y 的顺序）。
    /// 记进对局记录的这一步，重走时核对两边点之前看到的一样。
    /// </summary>
    public static void BoardSha256(CrystalSphereMinigame game, Span<byte> hash)
    {
        CrystalSphereCell[,] cells = game.cells;
        int width = cells.GetLength(0);
        int height = cells.GetLength(1);
        Span<byte> board = stackalloc byte[2 + width * height];
        board[0] = (byte)game.DivinationCount;
        board[1] = (byte)game.CrystalSphereTool;
        for (int x = 0; x < width; x++)
        {
            for (int y = 0; y < height; y++)
            {
                board[2 + x * height + y] = cells[x, y].IsHidden ? (byte)1 : (byte)0;
            }
        }
        SHA256.HashData(board, hash);
    }
}
