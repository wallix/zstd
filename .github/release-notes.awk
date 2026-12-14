# With -v v=X.Y.Z, print the GitHub release body from CHANGELOG.md: from
# below `## [X.Y.Z]` to the next section or the trailing link definitions.
index($0, "## [" v "]") == 1 { on = 1; next }
on && (/^## \[/ || /^\[[^]]*\]: /) { exit }
on { print }
