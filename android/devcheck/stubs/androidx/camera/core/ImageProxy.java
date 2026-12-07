package androidx.camera.core; public interface ImageProxy extends AutoCloseable { ImageInfo getImageInfo(); int getWidth(); int getHeight(); android.graphics.Bitmap toBitmap(); void close(); }
