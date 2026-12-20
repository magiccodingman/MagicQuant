using StbImageWriteSharp;
using static StbTrueTypeSharp.StbTrueType;

namespace MagicQuant.Services;

// CPU-only RGB surface. Use the same bundled glyphs on servers without fonts.
internal readonly record struct PlotLabel(string Text, int Left, int Top, int Right, int Bottom);

internal sealed class PlotCanvas(int width, int height, Action<PlotLabel>? inspect = null)
{
    private readonly byte[] pixels = new byte[checked(width * height * 3)];
    private static readonly Lazy<byte[]> Font = new(() =>
    {
        using var stream = typeof(PlotCanvas).Assembly.GetManifestResourceStream("MagicQuant.Lato.ttf")!;
        var bytes = new byte[stream.Length];
        stream.ReadExactly(bytes);
        return bytes;
    });
    private sealed class Atlas
    {
        internal readonly byte[] Coverage = new byte[1024 * 512];
        internal readonly stbtt_bakedchar[] Glyphs = new stbtt_bakedchar[95];
        internal Atlas(int size)
        {
            if (!stbtt_BakeFontBitmap(Font.Value, 0, size, Coverage, 1024, 512, 32, 95, Glyphs))
                throw new InvalidDataException("Chart font atlas overflow.");
        }
    }
    private readonly Dictionary<int,Atlas> fonts = [];
    private void Pixel(int x, int y, int color, double alpha)
    {
        if ((uint)x >= width || (uint)y >= height || alpha <= 0) return;
        int offset = 3 * (y * width + x);
        for (int k = 0; k < 3; k++)
        {
            int target = (color >> (16-8*k)) & 255;
            pixels[offset+k] = (byte)Math.Round(pixels[offset+k] * (1-alpha) + target*alpha);
        }
    }

    internal void Rect(int x, int y, int w, int h, int color)
    {
        for (int j = y; j < y+h; j++)
        for (int i = x; i < x+w; i++)
        {
            int n = 3*(j*width+i);
            pixels[n] = (byte)(color >> 16);
            pixels[n+1] = (byte)(color >> 8);
            pixels[n+2] = (byte)color;
        }
    }

    internal void Mark(int x, int y, int radius, int shape, int color, double opacity = 1)
    {
        for (int j = -radius*2; j <= radius*2; j++)
        for (int i = -radius*2; i <= radius*2; i++)
        {
            double distance = shape switch
            {
                1 => Math.Max(Math.Abs(i), Math.Abs(j)) * 1.1,
                2 => (Math.Abs(i)+Math.Abs(j)) * .74,
                3 => Math.Max(j*1.35, Math.Abs(i)*1.17 - j*.68),
                4 => Math.Max(-j*1.35, Math.Abs(i)*1.17 + j*.68),
                _ => Math.Sqrt(i*i+j*j)
            };
            Pixel(x+i, y+j, color, opacity * Math.Clamp(radius+.5-distance,0,1));
        }
    }

    internal void Text(string text, int x, int y, int size, int color, double align = 0, int limit = 2000)
    {
        if (!fonts.TryGetValue(size, out var font)) fonts[size] = font = new Atlas(size);
        stbtt_bakedchar Glyph(char c) => font.Glyphs[(c is >= ' ' and <= '~' ? c : '?')-32];
        float length = text.Sum(c => Glyph(c).xadvance);
        if (length > limit)
        {
            int n = 0;
            float room = limit - 3*Glyph('.').xadvance;
            while (n < text.Length && (room -= Glyph(text[n]).xadvance) >= 0) n++;
            text = text[..n]+"...";
            length = text.Sum(c => Glyph(c).xadvance);
        }
        double pos = x - length * align;
        int xMin = width, yMin = height, xMax = 0, yMax = 0;
        foreach (char c in text)
        {
            var g = Glyph(c);
            int left = (int)Math.Round(pos + g.xoff), top = y + (int)Math.Round(g.yoff);
            if (inspect != null && g.x1 > g.x0)
            {
                xMin = Math.Min(xMin,left);
                yMin = Math.Min(yMin,top);
                xMax = Math.Max(xMax,left + g.x1 - g.x0);
                yMax = Math.Max(yMax,top + g.y1 - g.y0);
            }
            for (int j = g.y0; j < g.y1; j++)
            for (int i = g.x0; i < g.x1; i++)
                Pixel(left+i-g.x0,top+j-g.y0,color,font.Coverage[j*1024+i]/255d);
            pos += g.xadvance;
        }
        inspect?.Invoke(new(text,xMin,yMin,xMax,yMax));
    }

    internal byte[] Png()
    {
        using var stream = new MemoryStream();
        new ImageWriter().WritePng(pixels, width, height, ColorComponents.RedGreenBlue, stream);
        return stream.ToArray();
    }
}
