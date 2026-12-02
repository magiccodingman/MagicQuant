namespace MagicQuant.Services;

/// <summary>Limits newly dispatched requests from the late conditional selection stages.</summary>
/// <remarks>One instance per selection run. The awaited rescue and restoration stages reserve
/// serially before dispatch, and batch workers do not access this instance.</remarks>
internal sealed class ConditionalDiscoveryBudget(int? limit)
{
    public int? Limit { get; } = limit;
    public int RescueRequests { get; private set; }
    public int RestorationRequests { get; private set; }

    public bool TryReserve(bool restoration)
    {
        if (Limit is int maximum && RescueRequests + RestorationRequests >= maximum)
            return false;

        if (restoration)
            RestorationRequests++;
        else
            RescueRequests++;
        return true;
    }
}
