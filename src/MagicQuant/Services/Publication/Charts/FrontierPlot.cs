using System.Globalization;
using System.Security.Cryptography;
using System.Text;

namespace MagicQuant.Services;

internal static class FrontierPlot
{
    private const int Width = 2160, Gap = 28, Margin = 54;
    private const int Ink = 0x11263D, Sub = 0x445D74, Green = 0x008453, White = 0xFFFFFF;
    private static readonly int[] Palette = [0x92561F,0x535974,0x8F3AA5,0xCF3E64,0x2166CE,
        0xAE3932,0x7640C5,0x94700B,0xDB650D,0x008398];

    internal static (int Color, int Shape) Style(string provider)
    {
        if (provider == "MagicQuant") return (Green,0);
        var hash = SHA256.HashData(Encoding.UTF8.GetBytes(provider));
        return (Palette[hash[0]%Palette.Length],1+hash[1]%4);
    }

    private sealed class Scale(double min, double max, bool log)
    {
        internal static Scale From(IEnumerable<double> values, bool vertical)
        {
            double low = values.Min(), high = values.Max();
            if (low == high)
            {
                var pad = high == 0 ? .001 : high*.025;
                low = Math.Max(0, low-pad);
                high += pad;
            }
            return vertical && low > 0 && high > 10*low
                ? new(Math.Log10(low), Math.Log10(high), true) : new(low, high, false);
        }
        internal bool Log => log;
        internal double At(double value) => ((log ? Math.Log10(value) : value)-min)/(max-min);
        // For narrow ranges show offsets instead of five identical rounded labels.
        private double Origin => !log && max-min < Math.Abs(min)*1e-4 ? min : 0;
        internal string Caption(string name) => Origin == 0 ? name :
            name+" above "+Origin.ToString("G12", CultureInfo.InvariantCulture);
        internal string Tick(int i)
        {
            double t = min+(max-min)*i/4;
            double value = log ? Math.Pow(10,t) : (min-Origin)+(max-min)*i/4;
            int digits = log ? 4 : Math.Clamp((int)Math.Ceiling(-Math.Log10((max-min)/4))+1,2,8);
            return value.ToString(log || max-min < 1e-7 ? "G4" : "F"+digits, CultureInfo.InvariantCulture);
        }
    }

    internal static byte[] Render(string model, FrontierChart chart, Action<PlotLabel>? inspect = null)
    {
        var panels = chart.Points.GroupBy(p => FrontierChart.Panel(p.Family))
            .OrderByDescending(g => int.TryParse(g.Key.Split('-')[0], out int bits) ? bits : 0)
            .ThenBy(g => g.Key,StringComparer.Ordinal).ToArray();
        var providers = chart.Points.Select(p => p.Provider).Distinct()
            .OrderByDescending(p => p == "MagicQuant").ThenBy(p => p,StringComparer.Ordinal).ToArray();
        int top = 276+((providers.Length+6)/7)*54;
        int[] heights = panels.Chunk(2).Select(pair => pair.Max(p => p.Count()) < 5 ? 430 : 520).ToArray();
        var c = new PlotCanvas(Width,top+heights.Sum()+Gap*heights.Length+24,inspect);
        c.Rect(0,0,Width,top+heights.Sum()+Gap*heights.Length+24,0xEEF3F7);
        c.Rect(0,0,Width,150,Ink);
        c.Rect(0,0,14,150,0x2CDA91);
        c.Text("MAGICQUANT    /    MEASURED FRONTIER", Margin,51,34,0x62E5AE);
        c.Text(model,Margin,119,66,White,limit:1280);
        c.Text(chart.Profile+"   /   reference "+chart.Reference[..12], Width-Margin,55,36,White,1,690);
        c.Text(chart.Basis+"   |   Lower KLD is better",Width-Margin,111,34,0xD6E1EE,1,740);
        for (int j=0;j<providers.Length;j++)
        {
            var (color,shape) = Style(providers[j]);
            int x=Margin+16+(j%7)*292, y=192+(j/7)*54;
            c.Mark(x,y,12,shape,color);
            c.Text(providers[j],x+25,y+12,39,Ink,limit:234);
        }
        int legend = top-49;
        c.Mark(72,legend,7,0,Sub,.45);
        c.Text("Other measurements",96,legend+10,34,Sub);
        c.Mark(511,legend,14,2,Ink);
        c.Mark(511,legend,10,2,White);
        c.Text("Provider frontier",543,legend+10,34,Sub);
        c.Mark(896,legend,13,0,Green);
        c.Text("MagicQuant frontier",925,legend+10,34,Sub);
        c.Text("Independent axes   /   smaller and lower is better",Width-Margin,legend+10,33,Sub,1);
        int half = (Width-2*Margin-Gap)/2;
        for (int j=0;j<panels.Length;j++)
        {
            bool full = panels.Length%2==1 && j==panels.Length-1;
            int h=heights[j/2];
            DrawPanel(c,chart,panels[j], Margin+(j%2)*(half+Gap),top,full ? Width-2*Margin : half,h);
            if (j%2==1) top += h+Gap;
        }
        return c.Png();
    }

    private static void DrawPanel(PlotCanvas c, FrontierChart chart, IGrouping<string,ChartSample> group,
        int left,int top,int width,int height)
    {
        double Size(ChartSample p) => p.Bytes/1e9;
        var xs = Scale.From(group.Select(Size),false);
        var ys = Scale.From(group.Select(p => p.Kld),true);
        c.Rect(left,top,width,height,White);
        c.Text(group.Key,left+32,top+57,53,Ink,limit:380);
        c.Text($"{group.Count()} measurements",left+width-30,top+53,32,Sub,1);
        c.Text(ys.Caption(ys.Log ? "KLD (log)" : "KLD"),left+32,top+102,30,Sub);
        int x0=left+175,x1=left+width-88,y0=top+142,y1=top+height-104;
        for (int j=0;j<=4;j++)
        {
            int x=x0+(x1-x0)*j/4, y=y1-(y1-y0)*j/4;
            c.Rect(x,y0,2,y1-y0,0xE2EAF1);
            c.Rect(x0,y,x1-x0,2,0xE2EAF1);
            c.Text(xs.Tick(j),x,y1+52,32,Sub,.5,160);
            c.Text(ys.Tick(j),x0-31,y+10,32,Sub,1,142);
        }
        c.Text(xs.Caption("Deployment size (GB)"),(x0+x1)/2,y1+90,30,Sub,.5);
        int Rank(ChartSample p) => p.Original && chart.Original.Contains((p.Bytes,p.Kld)) ? 2 :
            !p.Original && chart.Combined.Contains((p.Bytes,p.Kld)) ? 3 : p.Original ? 1 : 0;
        foreach (var p in group.OrderBy(Rank))
        {
            int x=x0+(int)Math.Round((x1-x0)*xs.At(Size(p))), y=y1-(int)Math.Round((y1-y0)*ys.At(p.Kld));
            var (color,shape) = Style(p.Provider);
            switch (Rank(p))
            {
                case 2:
                    c.Mark(x,y,17,shape,White);
                    c.Mark(x,y,15,shape,color);
                    c.Mark(x,y,9,shape,White);
                    break;
                case 3:
                    c.Mark(x,y,13,shape,White);
                    c.Mark(x,y,11,shape,color);
                    break;
                default:
                    c.Mark(x,y,p.Original?9:6,shape,color,p.Original?.8:.32);
                    break;
            }
        }
    }
}
