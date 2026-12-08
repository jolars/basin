export function linearTimeAxis(maxNs: number, left: number, width: number) {
    const maxTime = Math.max(1, maxNs);
    const decade = 10 ** Math.floor(Math.log10(maxTime));
    const limit = Math.ceil(maxTime / decade) * decade;
    const units = [
        { unit: "s", ns: 1e9 },
        { unit: "ms", ns: 1e6 },
        { unit: "µs", ns: 1e3 },
    ];
    const { unit, ns } = units.find((u) => limit >= u.ns) ?? {
        unit: "ns",
        ns: 1,
    };
    const x = (timeNs: number) => left + (timeNs / limit) * width;
    const ticks = Array.from({ length: 5 }, (_, i) => {
        const time = (i / 4) * limit;
        return {
            x: x(time),
            label: String(Number((time / ns).toPrecision(6))),
            anchor: i === 0 ? "start" : i === 4 ? "end" : "middle",
        };
    });
    return { x, ticks, unit };
}
