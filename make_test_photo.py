from PIL import Image
import piexif

# Create a simple test image
img = Image.new("RGB", (600, 400), color=(200, 220, 200))
img.save("test_no_exif.jpg")

# Inject EXIF GPS: Mumbai 19.0760, 72.8777
def deg_to_dms_rational(deg):
    d = int(deg)
    m = int((deg - d) * 60)
    s = int((((deg - d) * 60) - m) * 60 * 10000)
    return ((d, 1), (m, 1), (s, 10000))

lat = 19.0760
lon = 72.8777

gps_ifd = {
    piexif.GPSIFD.GPSVersionID: (2, 0, 0, 0),
    piexif.GPSIFD.GPSLatitudeRef: "N",
    piexif.GPSIFD.GPSLatitude: deg_to_dms_rational(lat),
    piexif.GPSIFD.GPSLongitudeRef: "E",
    piexif.GPSIFD.GPSLongitude: deg_to_dms_rational(lon),
}
exif_ifd = {
    piexif.ExifIFD.DateTimeOriginal: "2026:12:28 10:30:00",
}
exif_dict = {"0th": {}, "Exif": exif_ifd, "GPS": gps_ifd, "1st": {}, "thumbnail": None}
exif_bytes = piexif.dump(exif_dict)
img.save("test_with_mumbai_gps.jpg", exif=exif_bytes)
print("Created test_with_mumbai_gps.jpg")