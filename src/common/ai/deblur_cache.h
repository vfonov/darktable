/*
    This file is part of darktable,
    Copyright (C) 2026 darktable developers.

    darktable is free software: you can redistribute it and/or modify
    it under the terms of the GNU General Public License as published by
    the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version.

    darktable is distributed in the hope that it will be useful,
    but WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
    GNU General Public License for more details.

    You should have received a copy of the GNU General Public License
    along with darktable.  If not, see <http://www.gnu.org/licenses/>.
*/

#pragma once

#include "common/darktable.h"

/* the file with the stored result of the deblur module (src/iop/deblur.c)
   for an image and module instance (multi_priority): next to the image,
   named like its XMP sidecar (DSC00219.ARW.deblur.tif,
   DSC00219_01.ARW.deblur.tif for a duplicate, .deblur-<n>.tif for the
   instance n > 0), as the depth of depthfocus (depth.h). Where the image's
   folder is not writable, in the cache directory: one directory per
   library, files named by image id. for_writing: where to save a result,
   otherwise where an existing one would be. FALSE if there is no place */
gboolean dt_deblur_cache_path(const dt_imgid_t imgid,
                              const int instance,
                              const gboolean for_writing,
                              char *out,
                              const size_t size);

/* give the image `to` the stored result of the image `from`, if there is
   one, replacing its own. the file is shared through a hard link where
   possible, so it must never be written in place: save to a temporary
   file and rename it */
void dt_deblur_cache_copy(const dt_imgid_t from,
                          const dt_imgid_t to);

// clang-format off
// modelines: These editor modelines have been set for all relevant files by tools/update_modelines.py
// vim: shiftwidth=2 expandtab tabstop=2 cindent
// kate: tab-indents: off; indent-width 2; replace-tabs on; indent-mode cstyle; remove-trailing-spaces modified;
// clang-format on
