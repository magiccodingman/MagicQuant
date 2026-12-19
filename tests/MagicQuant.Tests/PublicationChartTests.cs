using System.Text.Json;
using MagicQuant.Services;
using Xunit;

namespace MagicQuant.Tests;

public class PublicationChartTests
{
    static ChartSample Sample(int i) => new($"map{i}", $"obs{i}", SelectionArchive.Hash("reference"),
        "corpus","evaluator","contract", (10L+i)*1000000000, 1d/(1+i), "MagicQuant","Q4_K_M",false);

    static ReleaseEntry[] Entries(SavedRun run,string action) => ReleaseNames.Assign("Demo",
        run.Rows.Select(r=> new ReleaseInput(new(),run,r,r.Id(run.Id),action,null)).ToList(),[]);

    [Fact]
    public void Engram_accounting_only_adds_present_companions()
    {
        string[] inventory = ["table.weight","table.scale","other.input_scale"];
        var names = ModelResourceFootprint.ExpandComponentNames(["table.weight"],inventory.Contains);
        Assert.True(names.SetEquals(["table.weight","table.scale"]));
    }

    [Fact]
    public void Eligibility_requires_bound_observations_and_honors_one_bit_policy()
    {
        var run=PublicationTests.Example("source");
        var proof=SelectionArchive.Hash("bound");
        var row=run.Rows[0] with { Observation=proof,Reference=proof,Evaluator=proof,Corpus=proof,
            EvaluationContract=proof,Family="IQ1_M",Curated=false };
        run=run with {Rows=[row,row with {Observation=null},row with {ScoreIssue="unresolved"},
            row with {EvaluationContract=null}, row with {Map=null},row with {Kld=null}]};
        Assert.Empty(ChartSample.Capture(run,true));
        var sample=Assert.Single(ChartSample.Capture(run,false));
        Assert.Equal("1-bit",FrontierChart.Panel(sample.Family));
        Assert.Equal(256,sample.Bytes);
        Assert.Equal("4-bit",FrontierChart.Panel("IQ4_NL"));
        Assert.Equal("6-bit",FrontierChart.Panel("Q6_K"));
    }

    [Fact]
    public void Full_scientific_archive_is_independent_of_every_distribution_action()
    {
        var lm=Sample(0) with { Provider="llama.cpp", Original=true, Family="Q8_0" };
        var dominated=lm with { Map="other",Provider="independent",Kld=2 };
        var run=PublicationTests.Example("source") with { Measurements=[lm,dominated,Sample(0),Sample(1),Sample(2),
            Sample(3) with { Reference=SelectionArchive.Hash("other") },Sample(4) with {Contract="different"}] };
        foreach(var action in new[]{"exclude","recipe","link","build"})
        {
            var charts=FrontierChart.Collect(Entries(run,action)).ToArray();
            Assert.Equal(3,charts.Length);
            var chart=Assert.Single(charts,x=>x.Points.Length>1);
            Assert.Equal(4,chart.Points.Length);
            Assert.Equal(2,chart.ProviderCount);
            Assert.Single(chart.Original);
            Assert.Equal(3,chart.Combined.Count);
            Assert.Contains(dominated,chart.Points);
            Assert.Contains(lm,chart.Points);
            Assert.DoesNotContain(Sample(0),chart.Points);
        }
        Assert.Equal(0x008453,FrontierPlot.Style("MagicQuant").Color);
        Assert.NotEqual(FrontierPlot.Style("MagicQuant"),FrontierPlot.Style("llama.cpp"));
    }

    [Fact]
    public void Rendered_label_bounds_do_not_overlap_or_clip()
    {
        var points = Enumerable.Range(0,16).Select(i => Sample(i) with
        {
            Provider = $"Publisher {i} with a very long name",
            Original = true, Bytes = 10000000000L+i,
            Kld = i < 8 ? Math.Pow(10,-i) : .01+i*1e-10,
            Family = i < 8 ? "IQ2_M" : new string('W',64)
        }).ToArray();
        var labels = new List<PlotLabel>();
        var png = FrontierPlot.Render(new string('W',128),
            new FrontierChart("test","NVFP4",true,points),labels.Add);
        int height = System.Buffers.Binary.BinaryPrimitives.ReadInt32BigEndian(png.AsSpan(20));
        Assert.Contains(labels,l => l.Text == "KLD (log)");
        Assert.Contains(labels,l => l.Text.StartsWith("KLD above"));
        foreach (var (a,i) in labels.Select((l,i) => (l,i)))
        {
            Assert.True(a.Left >= 0 && a.Right <= 2160 && a.Top >= 0 && a.Bottom <= height,a.ToString());
            foreach(var b in labels.Skip(i+1))
                Assert.True(a.Right+4 <= b.Left || b.Right+4 <= a.Left ||
                    a.Bottom+4 <= b.Top || b.Bottom+4 <= a.Top, $"{a} overlaps {b}");
        }
    }

    [Fact]
    public async Task Combined_assets_are_allowlisted_and_replacement_preserves_prior_card()
    {
        var root=Directory.CreateTempSubdirectory().FullName;
        try
        {
            var files=new List<string>();
            foreach(var name in new[]{"dense","sparse"})
            {
                var run=PublicationTests.Example(name) with { Measurements=name=="dense"
                    ? Enumerable.Range(0,200).Select(Sample).ToArray()
                    : [Sample(0) with { Original=true,Provider="new provider",Kld=0 }] };
                var file=Path.Combine(root,name+".json");
                await SelectionArchive.Save(file,run,default);
                files.Add(file);
            }
            var plan=PublicationPlan.Create(files,Path.Combine(root,"out"),root);
            foreach(var policy in plan.Runs) policy.Default=policy.Provider="recipe";
            await ReleaseWriter.Write(plan,ReleaseNames.Assign(plan),default);
            string card=Path.Combine(plan.Output,"README.md");
            var before=File.ReadAllText(card);
            var index=JsonSerializer.Deserialize<ReleaseIndex>(File.ReadAllText(Path.Combine(plan.Output,ReleaseWriter.Index)))!;
            Assert.Equal(2,index.Assets!.Count);
            Assert.Contains("## Quantization Frontier",before);
            plan.Prefix="Changed";
            using var cancel=new CancellationTokenSource();
            await Assert.ThrowsAnyAsync<OperationCanceledException>(()=>
                ReleaseWriter.Write(plan,ReleaseNames.Assign(plan),cancel.Token,cancel.Cancel));
            Assert.Equal(before,File.ReadAllText(card));
            foreach(var (name,digest) in index.Assets)
            {
                Assert.StartsWith("assets/",name);
                Assert.Contains(name,index.Distribution!);
                Assert.Contains("]("+name+")",before);
                var path=Path.Combine(plan.Output,name);
                Assert.Equal(digest,SelectionArchive.Digest(path));
                Assert.Equal(new byte[]{137,80,78,71,13,10,26,10},File.ReadAllBytes(path)[..8]);
            }
        }
        finally { Directory.Delete(root,true); }
    }
}
