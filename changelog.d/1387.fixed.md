`answer_match` reads the digits right after a multiplier as the last places of its number: `3万5000円` and
`1만5000여 명` write 35,000 and 15,000, not 5,000 too, so they no longer match a gold of 5,000
(`metadata.answer_type: number`). As a phrase, `5000` no longer matches `资本金为3万5000`, nor `7,500 kW`
`出力3万7,500kW`.
