using MagicQuant.Services;
using MQ.DB.Models;
using Xunit;

namespace MagicQuant.Tests;

public class OneBitSearchTests
{
    [Fact]
    public void SearchCanBeRestoredWithoutRemovingDefinitions()
    {
        bool previous = OneBitSearch.Disabled;
        try
        {
            OneBitSearch.Configure(true);
            foreach (var family in new[] { BaselineQuants.IQ1_S, BaselineQuants.IQ1_M })
            {
                Assert.DoesNotContain(family, BaselineQuants.GetLearningBaselines(true));
                Assert.DoesNotContain(family, BaselineQuants.GetGroupCombinationCandidates(true, true));
                Assert.Contains(family, BaselineQuants.GetAllRecognizedBaselines());
            }
            Assert.False(OneBitSearch.Blocks(BaselineQuants.IQ2_M.UniqueId));
            var donor = BaselineQuants.Q8_0 with { UniqueId = 107, Names = ["mixed-IQ3_S"], IsCustomBaseline = true };
            Assert.False(QuantizationService.ExcludeOneBit(donor, ["F32", "IQ2_S"]));
            Assert.True(QuantizationService.ExcludeOneBit(donor, ["F32", "IQ1_M"]));
            var hybrid = new TensorConfig(0, 0, 0, 0, 0, 0, BaselineQuants.EncodeTensorConfigGroupSlot(donor), 0, 0, 0);
            Assert.True(OneBitSearch.Blocks(hybrid));
            OneBitSearch.Configure(false);
            Assert.False(OneBitSearch.Blocks(hybrid));
            Assert.False(OneBitSearch.Blocks(BaselineQuants.IQ1_S.UniqueId));
            Assert.False(QuantizationService.ExcludeOneBit(donor, ["IQ1_M"]));
        }
        finally { OneBitSearch.Configure(previous); }
    }

    [Theory]
    [InlineData("IQ1_S")]
    [InlineData("iq1_m")]
    [InlineData("TQ1_0")]
    [InlineData("Q1_0")]
    public void MatchesFormatAndFilename(string format)
    {
        Assert.True(OneBitSearch.Named($"model-{format}-00001-of-00002.gguf"));
        Assert.True(OneBitSearch.IsFormat(format));
        Assert.False(OneBitSearch.Named("model-IQ2_S.gguf"));
    }
}
