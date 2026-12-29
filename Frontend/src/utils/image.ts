/** 把上传的图片居中裁成 192×192，避免把原图存进资料文件；同时去掉拍摄信息。 */
import { tx } from './i18n';
export async function shrinkImage(file: File, size = 192): Promise<string> {
  let bitmap: ImageBitmap;
  try {
    bitmap = await createImageBitmap(file);
  } catch {
    throw new Error(tx('无法读取这张图片，请换一张 PNG、JPEG 或 WebP'));
  }
  const canvas = document.createElement('canvas');
  canvas.width = canvas.height = size;
  const side = Math.min(bitmap.width, bitmap.height);
  canvas
    .getContext('2d')!
    .drawImage(bitmap, (bitmap.width - side) / 2, (bitmap.height - side) / 2, side, side, 0, 0, size, size);
  bitmap.close();
  return canvas.toDataURL('image/webp', 0.88);
}
