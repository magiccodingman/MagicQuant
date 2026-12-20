namespace MagicQuant.Services;

/// <summary>Limits newly dispatched requests from the late conditional selection stages.</summary>
/// <remarks>One instance per selection run. The awaited near-miss, rescue and restoration stages reserve
/// serially before dispatch, and batch workers do not access this instance.</remarks>
internal sealed class ConditionalDiscoveryBudget(int? limit)
{
    public int? Limit { get; } = limit;
    public int NearMissRequests { get; private set; }
    public int RescueRequests { get; private set; }
    public int RestorationRequests { get; private set; }

    private bool HasCapacity => Limit is not int maximum ||
        NearMissRequests + RescueRequests + RestorationRequests < maximum;

    public bool TryReserveNearMiss(bool hasCompatibleMeasurement)
    {
        if (hasCompatibleMeasurement)
            return true;
        if (!HasCapacity)
            return false;
        NearMissRequests++;
        return true;
    }

    public bool TryReserve(bool restoration)
    {
        if (!HasCapacity)
            return false;

        if (restoration)
            RestorationRequests++;
        else
            RescueRequests++;
        return true;
    }
}
