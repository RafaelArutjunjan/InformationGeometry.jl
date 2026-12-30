module InformationGeometryLibGEOSExt


using InformationGeometry, LibGEOS

import InformationGeometry: ToGeos, UnionPolygons, ConsistentElDims


function ToGeos(pointlist::AbstractVector{<:AbstractVector{<:Number}})
    @assert 2 == ConsistentElDims(pointlist)
    io = IOBuffer();    print(io, "POLYGON((")
    for point in pointlist
        print(io, point[1], " ", point[2], ",")
    end
    print(io, pointlist[1][1], " ", pointlist[1][2], "))")
    geom = LibGEOS.readgeom(String(take!(io)))
    LibGEOS.isValid(geom) || throw(ArgumentError("Invalid polygon: $(LibGEOS.isValidReason(geom)). For CastShadow, check that the slice planes do not collapse when projected onto the requested directions."))
    geom
end
UnionPolygons(p1::AbstractVector{<:AbstractVector{<:Number}}, p2::AbstractVector{<:AbstractVector{<:Number}}) = LibGEOS.GeoInterface.coordinates(UnionPolygons(ToGeos(p1), ToGeos(p2)))[1]
function UnionPolygons(p1::Union{LibGEOS.Polygon,LibGEOS.MultiPolygon}, p2::Union{LibGEOS.Polygon,LibGEOS.MultiPolygon})
    result = LibGEOS.union(p1, p2)
    if p1 isa LibGEOS.MultiPolygon || p2 isa LibGEOS.MultiPolygon || result isa LibGEOS.MultiPolygon
        @warn "Union involves a MultiPolygon; returning its convex hull. Gaps and holes may be filled."
        return LibGEOS.convexhull(result)
    end
    result
end


end # module