const superscripts = "⁰¹²³⁴⁵⁶⁷⁸⁹";

export function powerOfTen(exponent: number): string {
    const digits = String(Math.abs(exponent))
        .split("")
        .map((digit) => superscripts[Number(digit)])
        .join("");
    return `10${exponent < 0 ? "⁻" : ""}${digits}`;
}
