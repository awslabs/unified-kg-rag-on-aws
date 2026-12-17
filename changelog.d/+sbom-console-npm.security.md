The release SBOM lists the npm packages the wheel's console client bundles (the runtime packages of
`console/web/package-lock.json`, fonts included) with their `pkg:npm` purls, declared licences and integrity hashes;
it listed only the Python lock, so an advisory scan of the attested SBOM missed the JavaScript the wheel serves.
